// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc's `sin`, `cos`, `tan`, `atan` and `atan2` on a fixed
// set of inputs, for `crates/spyres-math/tests/math/glibc_trig_vectors.rs`
// (#1301).
//
// The vectors are the expected values for `spyres_math::glibc::{sin, cos,
// tan, atan, atan2}`, a transcription of glibc 2.39's `__sin_fma`,
// `__cos_fma`, `__tan_fma`, `__atan_fma` and `__ieee754_atan2_fma` paths.
// They must be generated on x86_64 Linux with glibc 2.39 on a CPU with FMA and
// AVX2, where glibc's ifunc selects those variants
// (`sysdeps/x86_64/fpu/multiarch/ifunc-avx-fma4.h`); the program refuses to
// run anywhere else, and with `GLIBC_TUNABLES` set, since that can mask CPU
// features from the resolver.
//
// Output:
//   * `[<fn>:explicit]`: one `<input_hex16> <output_hex16>` line per input
//     (`sin`, `cos`, `tan`, `atan`) or `<y_hex16> <x_hex16> <output_hex16>`
//     (`atan2`): the edge cases below (for `atan2` every edge pair), then the
//     first `EXPLICIT` inputs of the stream.
//   * `[<fn>:digest]`: for each chunk of `CHUNK` consecutive stream inputs,
//     `<chunk_index> <count> <fnv1a64_hex16>`, the FNV-1a 64 digest of the
//     outputs' little-endian bit patterns, for `COUNT` inputs in total.
// The input stream is SplitMix64 from `SEED`, mapped to twelve input classes
// by index (`in1()`); the Rust test regenerates it from the same seed. Each
// element draws two numbers (`atan2`: four: `x` from the first two and `y`
// from the last two).
//
// Build and run (no optimisation, `-fno-builtin`, no contraction, calls
// through volatile pointers, so nothing is folded at compile time or
// inlined):
//   gcc -O0 -fno-builtin -ffp-contract=off -o gen_glibc_trig_vectors gen_glibc_trig_vectors.c -lm
//   ./gen_glibc_trig_vectors "$(ldd --version | head -n 1)" > glibc_trig_vectors.txt
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000001301)
#define COUNT 10000000
#define CHUNK 1000000
#define EXPLICIT 4096

#define SIGN UINT64_C(0x8000000000000000)
#define MANT UINT64_C(0x000fffffffffffff)
#define EXPM UINT64_C(0x7ff0000000000000)
#define PIO2 UINT64_C(0x3ff921fb54442d18)
#define TWO52 UINT64_C(0x4330000000000000)

static uint64_t sm_state;
static uint64_t splitmix64(void) {
  uint64_t z = (sm_state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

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

// Region boundaries of the glibc routines (the `k` limits of `s_sin.c`, the
// `g1..g5` of `s_tan.c`, `A..E` of `s_atan.c`, `twom500` of `e_atan2.c`) and
// a few round values.
static const uint64_t TH[] = {
    UINT64_C(0x3fc020c49ba5e354), UINT64_C(0x3feb60008637bd06),
    UINT64_C(0x400368fd9fd36f7e), UINT64_C(0x419921fb38000000),
    UINT64_C(0x4197d78400000000), UINT64_C(0x4039000000000000),
    UINT64_C(0x3fe92f1a9fbe76c9), UINT64_C(0x3faf212d77318fc5),
    UINT64_C(0x3e4b096cfa78006b), UINT64_C(0x3fb0000000000000),
    UINT64_C(0x4030000000000000), UINT64_C(0x43349f9de2ebd000),
    UINT64_C(0x3e4bb3d9998b6d36), UINT64_C(0x3e50000000000000),
    UINT64_C(0x3e40000000000000), UINT64_C(0x5f30000000000000),
    UINT64_C(0x20b0000000000000), UINT64_C(0x0010000000000000),
    UINT64_C(0x3c90000000000000), UINT64_C(0x3ff0000000000000),
    UINT64_C(0x4008000000000000), UINT64_C(0x401c000000000000),
    UINT64_C(0x3feb600000000000), UINT64_C(0x400368fd00000000),
    UINT64_C(0x419921fb00000000), UINT64_C(0x3e4b096c00000000),
    UINT64_C(0x3faf212d00000000), UINT64_C(0x3fe92f1a00000000),
    UINT64_C(0x3e4bb67a00000000), UINT64_C(0x43349ff200000000),
};
#define N_TH (sizeof TH / sizeof TH[0])

// `x` rounded to an integer-valued double (ties to even), as the sum with
// +-2^52; `x` already integral above 2^52.
static double rint52(double x) {
  double t = dbl(TWO52 | (bits(x) & SIGN));
  if ((bits(x) & ~SIGN) >= TWO52) return x;
  volatile double s = x + t;
  return s - t;
}

// Input class `c % 12`; `u` supplies sign and mantissa, `e` the exponent.
static uint64_t in1(uint64_t c, uint64_t u, uint64_t e) {
  uint64_t sign = u & SIGN, m = u & MANT;
  switch (c % 12) {
    case 0: return u;
    case 1: return sign | m | ((0x3c0 + e % 0x80) << 52);
    case 2: return sign | m | ((0x3f0 + e % 0x20) << 52);
    case 3: return sign | m | ((0x3fe + e % 6) << 52);
    case 4: return sign | m | ((0x3fe + e % 0x1a) << 52);
    case 5: return sign | m | ((0x400 + e % 0x400) << 52);
    case 6: return sign | m;
    case 7: {
      volatile double k = (double)(int64_t)(e % 2000000) - 1000000.0;
      if (c % 24 == 7) k = k * 1000.0;
      volatile double x = k * dbl(PIO2);
      return bits(x) + (u % 9) - 4;
    }
    case 8: {
      double x = dbl(sign | m | ((0x3ff + 27 + e % 0x3a0) << 52));
      volatile double q = x / dbl(PIO2);
      volatile double r = rint52(q) * dbl(PIO2);
      return bits(r) + (u % 5) - 2;
    }
    case 9: {
      uint64_t b = TH[e % N_TH] +
                   (uint64_t)((int64_t)(u % 65) - 32) * (1 + (u >> 16) % 3);
      return b | (((u >> 40) & 1) ? 0 : sign);
    }
    case 10: return sign | m | ((0x3ff - e % 4) << 52);
    default: return sign | (e & EXPM) | m;
  }
}

// `atan2` input pair `(y, x)` for stream index `i` from four draws.
static void in2(uint64_t i, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
                uint64_t *y, uint64_t *x) {
  *x = in1(i, u1, u2);
  *y = in1(i + 1 + u4 % 11, u3, u4);
  if (i % 3 == 0)
    *y = ((*x & EXPM) | (*y & (SIGN | MANT))) + ((u4 % 41) << 52) -
         (UINT64_C(20) << 52);
}

static const uint64_t EDGE[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
    UINT64_C(0x000fffffffffffff), UINT64_C(0x800fffffffffffff),
    UINT64_C(0x0010000000000000), UINT64_C(0x8010000000000000),
    UINT64_C(0x7fefffffffffffff), UINT64_C(0xffefffffffffffff),
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
    UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000000),
    UINT64_C(0x7ff8000000000013), UINT64_C(0xfff8000000000013),
    UINT64_C(0x7ff0000000000001), UINT64_C(0xfff0000000000001),
    UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000),
    UINT64_C(0x3ff921fb54442d18), UINT64_C(0xbff921fb54442d18),
    UINT64_C(0x400921fb54442d18), UINT64_C(0xc00921fb54442d18),
    UINT64_C(0x3fe0000000000000), UINT64_C(0x4000000000000000),
    UINT64_C(0x4024000000000000), UINT64_C(0x4059000000000000),
    UINT64_C(0x419921fb54442d18), UINT64_C(0x419921fb54442d19),
    UINT64_C(0x4197d78400000000), UINT64_C(0x4197d78400000001),
    UINT64_C(0x3e4b096c00000000), UINT64_C(0x3e4b096c00000001),
    UINT64_C(0x3e4bb67a00000000), UINT64_C(0x3e4bb679ffffffff),
    UINT64_C(0x43349ff200000000), UINT64_C(0x43349ff1ffffffff),
    UINT64_C(0x5f30000000000000), UINT64_C(0x20b0000000000000),
    UINT64_C(0x5f30000000000001), UINT64_C(0x20afffffffffffff),
    UINT64_C(0x7e37e43c8800759c), UINT64_C(0x4d00000000000000),
    UINT64_C(0x39b4484bfeebc2a0), UINT64_C(0x3fb999999999999a),
};
#define N_EDGE (sizeof EDGE / sizeof EDGE[0])

typedef double (*fn1_t)(double);
typedef double (*fn2_t)(double, double);
static fn1_t volatile fn_sin = sin;
static fn1_t volatile fn_cos = cos;
static fn1_t volatile fn_tan = tan;
static fn1_t volatile fn_atan = atan;
static fn2_t volatile fn_atan2 = atan2;

static uint64_t fnv(uint64_t h, uint64_t y) {
  for (int k = 0; k < 8; k++) {
    h ^= (y >> (8 * k)) & 0xff;
    h *= UINT64_C(0x100000001b3);
  }
  return h;
}

static void section1(const char *name, fn1_t volatile *f) {
  printf("[%s:explicit]\n", name);
  for (size_t j = 0; j < N_EDGE; j++)
    printf("%016" PRIX64 " %016" PRIX64 "\n", EDGE[j], bits((*f)(dbl(EDGE[j]))));
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t u1 = splitmix64(), u2 = splitmix64();
    uint64_t x = in1(i, u1, u2);
    printf("%016" PRIX64 " %016" PRIX64 "\n", x, bits((*f)(dbl(x))));
  }
  printf("[%s:digest]\n", name);
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t u1 = splitmix64(), u2 = splitmix64();
    h = fnv(h, bits((*f)(dbl(in1(i, u1, u2)))));
    if (i % CHUNK == CHUNK - 1)
      printf("%" PRIu64 " %d %016" PRIX64 "\n", i / CHUNK, CHUNK, h);
  }
}

static void section2(void) {
  printf("[atan2:explicit]\n");
  for (size_t a = 0; a < N_EDGE; a++)
    for (size_t b = 0; b < N_EDGE; b++)
      printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", EDGE[a], EDGE[b],
             bits(fn_atan2(dbl(EDGE[a]), dbl(EDGE[b]))));
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t u1 = splitmix64(), u2 = splitmix64(), u3 = splitmix64(),
             u4 = splitmix64(), y, x;
    in2(i, u1, u2, u3, u4, &y, &x);
    printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", y, x,
           bits(fn_atan2(dbl(y), dbl(x))));
  }
  printf("[atan2:digest]\n");
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t u1 = splitmix64(), u2 = splitmix64(), u3 = splitmix64(),
             u4 = splitmix64(), y, x;
    in2(i, u1, u2, u3, u4, &y, &x);
    h = fnv(h, bits(fn_atan2(dbl(y), dbl(x))));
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
    fprintf(stderr, "CPU lacks FMA or AVX2: glibc would not select *_fma\n");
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
  printf("# Host glibc sin/cos/tan/atan/atan2 vectors for spyres_math::glibc (#1301)\n");
  printf("# generator: gen_glibc_trig_vectors.c (gcc -O0 -fno-builtin -ffp-contract=off)\n");
  printf("# host: x86_64 Linux, %s\n", argv[1]);
  printf("# glibc_version: %s (%s)\n", gnu_get_libc_version(),
         gnu_get_libc_release());
  printf("# cpu_path: FMA+AVX2 (ifunc selects __sin_fma, __cos_fma, __tan_fma, __atan_fma, __ieee754_atan2_fma)\n");
  printf("# symbols: sin@GLIBC_2.2.5, cos@GLIBC_2.2.5, tan@GLIBC_2.2.5, atan@GLIBC_2.2.5, atan2@GLIBC_2.2.5\n");
  printf("# seed: 0x%016" PRIX64 "\n", SEED);
  printf("# count: %d\n", COUNT);
  printf("# chunk: %d\n", CHUNK);
  printf("# explicit_stream: %d\n", EXPLICIT);
  printf("# format_explicit: <input_hex16> <output_hex16> (atan2: <y_hex16> <x_hex16> <output_hex16>)\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");
  section1("sin", &fn_sin);
  section1("cos", &fn_cos);
  section1("tan", &fn_tan);
  section1("atan", &fn_atan);
  section2();
  return 0;
}
