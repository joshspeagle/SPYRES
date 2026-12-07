// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc's `log` and `log10` on a fixed set of inputs, for
// `crates/spyres-math/tests/glibc_log_vectors.rs` (#198).
//
// The vectors are the expected values for `spyres_math::glibc::{log, log10}`,
// a transcription of glibc 2.39's `__log_fma` path. They must be generated on
// x86_64 Linux with glibc 2.39 on a CPU with FMA and AVX2, where glibc's ifunc
// selects `__log_fma`; the program refuses to run anywhere else, and with
// `GLIBC_TUNABLES` set, since that can mask CPU features from the resolver.
//
// Output:
//   * `[<fn>:explicit]`: one `<input_hex16> <output_hex16>` line per input:
//     the edge cases below, then the first `EXPLICIT` inputs of the stream.
//   * `[<fn>:digest]`: for each chunk of `CHUNK` consecutive stream inputs,
//     `<chunk_index> <count> <fnv1a64_hex16>`, the FNV-1a 64 digest of the
//     outputs' little-endian bit patterns, for `COUNT` inputs in total.
// The input stream is SplitMix64 from `SEED`, mapped to eight input classes
// by index (`input()`); the Rust test regenerates it from the same seed.
//
// Build and run (no optimisation, `-fno-builtin`, calls through volatile
// pointers, so nothing is folded at compile time or inlined):
//   gcc -O0 -fno-builtin -o gen_glibc_log_vectors gen_glibc_log_vectors.c -lm
//   ./gen_glibc_log_vectors "$(ldd --version | head -n 1)" > glibc_log_vectors.txt
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000000198)
#define COUNT 10000000
#define CHUNK 1000000
#define EXPLICIT 8192

static const uint64_t LO = UINT64_C(0x3fee000000000000);  // 1 - 0x1p-4
static const uint64_t HI = UINT64_C(0x3ff1090000000000);  // 1 + 0x1.09p-4

static uint64_t sm_state;
static uint64_t splitmix64(void) {
  uint64_t z = (sm_state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

// Input class by stream index: every bit pattern, positive normals, positive
// finite values, glibc's near-1 interval [LO, HI), 1 +- 2^24 ulp,
// subnormals, [0.5, 2), and +-2^16 ulp around LO, HI, OFF and 0x1p-1022.
static uint64_t input(uint64_t i, uint64_t u) {
  static const uint64_t edges[4] = {UINT64_C(0x3fee000000000000),
                                    UINT64_C(0x3ff1090000000000),
                                    UINT64_C(0x3fe6000000000000),
                                    UINT64_C(0x0010000000000000)};
  switch (i % 8) {
    case 0: return u;
    case 1:
      return UINT64_C(0x0010000000000000) +
             u % (UINT64_C(0x7ff0000000000000) - UINT64_C(0x0010000000000000));
    case 2: return u % UINT64_C(0x7ff0000000000000);
    case 3: return LO + u % (HI - LO);
    case 4:
      return UINT64_C(0x3ff0000000000000) - (UINT64_C(1) << 24) +
             u % (UINT64_C(1) << 25);
    case 5: return u & UINT64_C(0x000fffffffffffff);
    case 6:
      return UINT64_C(0x3fe0000000000000) + u % UINT64_C(0x0020000000000000);
    default:
      return edges[u >> 62] - (UINT64_C(1) << 16) + u % (UINT64_C(1) << 17);
  }
}

static const uint64_t EDGE[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
    UINT64_C(0x000fffffffffffff), UINT64_C(0x0008000000000000),
    UINT64_C(0x0010000000000000), UINT64_C(0x7fefffffffffffff),
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
    UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000000),
    UINT64_C(0x7ff8000000000013), UINT64_C(0xfff8000000000013),
    UINT64_C(0x7ff0000000000001), UINT64_C(0xfff0000000000001),
    UINT64_C(0xbff0000000000000), UINT64_C(0x3ff0000000000000),
    UINT64_C(0x3fefffffffffffff), UINT64_C(0x3ff0000000000001),
    UINT64_C(0x3fee000000000000), UINT64_C(0x3fedffffffffffff),
    UINT64_C(0x3ff1090000000000), UINT64_C(0x3ff108ffffffffff),
    UINT64_C(0x3fe6000000000000), UINT64_C(0x3fe5ffffffffffff),
    UINT64_C(0x4000000000000000), UINT64_C(0x3fe0000000000000),
    UINT64_C(0x4005bf0a8b145769), UINT64_C(0x4024000000000000),
    UINT64_C(0x4059000000000000), UINT64_C(0x3fb999999999999a),
    UINT64_C(0x3fec87b2e8d21e1b),  // #198 first divergence, rsp_relax_env
};

typedef double (*fn_t)(double);
static fn_t volatile fn_log = log;
static fn_t volatile fn_log10 = log10;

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

static void section(const char *name, fn_t volatile *f) {
  printf("[%s:explicit]\n", name);
  for (size_t j = 0; j < sizeof EDGE / sizeof EDGE[0]; j++)
    printf("%016" PRIX64 " %016" PRIX64 "\n", EDGE[j], bits((*f)(dbl(EDGE[j]))));
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t x = input(i, splitmix64());
    printf("%016" PRIX64 " %016" PRIX64 "\n", x, bits((*f)(dbl(x))));
  }
  printf("[%s:digest]\n", name);
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t y = bits((*f)(dbl(input(i, splitmix64()))));
    for (int k = 0; k < 8; k++) {
      h ^= (y >> (8 * k)) & 0xff;
      h *= UINT64_C(0x100000001b3);
    }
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
    fprintf(stderr, "CPU lacks FMA or AVX2: glibc would not select __log_fma\n");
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
  printf("# Host glibc log/log10 vectors for spyres_math::glibc (#198)\n");
  printf("# generator: gen_glibc_log_vectors.c (gcc -O0 -fno-builtin)\n");
  printf("# host: x86_64 Linux, %s\n", argv[1]);
  printf("# glibc_version: %s (%s)\n", gnu_get_libc_version(),
         gnu_get_libc_release());
  printf("# cpu_path: FMA+AVX2 (ifunc selects __log_fma)\n");
  printf("# symbols: log@GLIBC_2.29, log10@GLIBC_2.2.5\n");
  printf("# seed: 0x%016" PRIX64 "\n", SEED);
  printf("# count: %d\n", COUNT);
  printf("# chunk: %d\n", CHUNK);
  printf("# explicit_stream: %d\n", EXPLICIT);
  printf("# format_explicit: <input_hex16> <output_hex16>\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");
  section("log", &fn_log);
  section("log10", &fn_log10);
  return 0;
}
