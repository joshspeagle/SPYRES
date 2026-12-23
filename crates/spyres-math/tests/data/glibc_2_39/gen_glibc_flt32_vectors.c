// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc 2.39 `expf`, `logf`, and `atanf` on a fixed set of
// inputs (edges, first `EXPLICIT` stream values, and FNV-1a digests over
// `COUNT` seeded inputs), for `crates/spyres-math/tests/math/glibc_flt32_vectors.rs`
// (#172).
//
// Must be run on x86_64 Linux with glibc 2.39 on a CPU with FMA and AVX2
// (and without `GLIBC_TUNABLES`), where the ifunc resolvers select
// `__expf_fma` and `__logf_fma` and `atanf` is baseline SSE.
//
// Build and run:
//   gcc -O0 -fno-builtin -o gen_glibc_flt32_vectors gen_glibc_flt32_vectors.c -lm
//   ./gen_glibc_flt32_vectors "$(ldd --version | head -n 1)" > glibc_flt32_vectors.txt
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000000172)
#define COUNT 10000000
#define CHUNK 1000000
#define EXPLICIT 4096

static uint64_t sm_state;
static uint64_t splitmix64(void) {
  uint64_t z = (sm_state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

static float f32_from_bits(uint32_t b) {
  float x;
  memcpy(&x, &b, sizeof x);
  return x;
}

static uint32_t f32_to_bits(float x) {
  uint32_t b;
  memcpy(&b, &x, sizeof b);
  return b;
}

static uint64_t fnv1a_step_u32(uint64_t h, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    h ^= (v >> (8 * i)) & 0xffU;
    h *= UINT64_C(0x100000001b3);
  }
  return h;
}

static uint32_t expf_input(uint64_t i, uint64_t u) {
  uint32_t r = (uint32_t)u;
  switch (i % 6) {
    case 0: return r;
    case 1: return 0xc2d00000U + (r % (0x42b20000U - 0xc2d00000U + 1U)); /* mixed finite/exp */
    case 2: return 0x40000000U + (r % (0x42b40000U - 0x40000000U)); /* [2, 90] */
    case 3: return 0xc0000000U + (r % (0xc2d40000U - 0xc0000000U)); /* [-106, -2] */
    case 4: return 0x3f800000U - (1U << 12) + (r % (1U << 13));     /* near 1 */
    default: return r & 0x00ffffffU;                                /* subnormals & tiny */
  }
}

static uint32_t logf_input(uint64_t i, uint64_t u) {
  uint32_t r = (uint32_t)u;
  switch (i % 6) {
    case 0: return r;
    case 1: return 0x00800000U + (r % (0x7f800000U - 0x00800000U)); /* positive normal */
    case 2: return r % 0x7f800000U;                                 /* positive finite */
    case 3: return 0x3f330000U + (r % (0x3fb30000U - 0x3f330000U)); /* [OFF, 2*OFF] */
    case 4: return 0x3f800000U - (1U << 12) + (r % (1U << 13));     /* near 1 */
    default: return r & 0x007fffffU;                                /* subnormals */
  }
}

static uint32_t atanf_input(uint64_t i, uint64_t u) {
  uint32_t r = (uint32_t)u;
  static const uint32_t edges[4] = {0x3ee00000U, 0x3f300000U, 0x3f980000U, 0x401c0000U};
  switch (i % 6) {
    case 0: return r;
    case 1: return (r & 0x80000000U) | (0x3e000000U + (r % 0x03000000U)); /* [0.125, 8] */
    case 2: return (r & 0x80000000U) | (edges[(u >> 62) & 3] - 4096U + (r % 8192U));
    case 3: return (r & 0x80000000U) | (0x4bffff00U + (r % 512U)); /* near 2^25 */
    case 4: return (r & 0x80000000U) | (0x30ffff00U + (r % 512U)); /* near 2^-29 */
    default: return (r & 0x80000000U) | (r & 0x007fffffU);     /* subnormals */
  }
}

static const uint32_t EDGE[] = {
    0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U,
    0x007fffffU, 0x807fffffU, 0x00800000U, 0x80800000U,
    0x3f800000U, 0xbf800000U, 0x40000000U, 0xc0000000U,
    0x41200000U, 0xc1200000U, 0x42b00000U, 0xc2b00000U,
    0x42b17217U, 0x42b17218U, 0xc2ce8eceU, 0xc2ce8ecfU,
    0xc2ce8ed0U, 0xc2cff1b3U, 0xc2cff1b4U, 0xc2cff1b5U,
    0x3ee00000U, 0x3edfffffU, 0x3f300000U, 0x3f2fffffU,
    0x3f980000U, 0x3f97ffffU, 0x401c0000U, 0x401bffffU,
    0x4c000000U, 0x4bffffffU, 0xcc000000U, 0x31000000U,
    0x30ffffffU, 0x7f7fffffU, 0xff7fffffU, 0x7f800000U,
    0xff800000U, 0x7fc00000U, 0xffc00000U, 0x7f800013U,
    0xff800013U, 0x7fc00013U, 0xffc00013U,
};

typedef float (*fn_t)(float);

static void emit(const char *name, fn_t fn, uint32_t (*gen)(uint64_t, uint64_t)) {
  volatile fn_t f = fn;
  printf("[%s:explicit]\n", name);
  for (size_t i = 0; i < sizeof(EDGE) / sizeof(EDGE[0]); ++i) {
    uint32_t out = f32_to_bits(f(f32_from_bits(EDGE[i])));
    printf("%08" PRIx32 " %08" PRIx32 "\n", EDGE[i], out);
  }
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; ++i) {
    uint32_t in = gen(i, splitmix64());
    uint32_t out = f32_to_bits(f(f32_from_bits(in)));
    printf("%08" PRIx32 " %08" PRIx32 "\n", in, out);
  }
  printf("[%s:digest]\n", name);
  sm_state = SEED;
  uint64_t h = UINT64_C(0xcbf29ce484222325);
  uint64_t chunk_idx = 0;
  for (uint64_t i = 0; i < COUNT; ++i) {
    uint32_t in = gen(i, splitmix64());
    uint32_t out = f32_to_bits(f(f32_from_bits(in)));
    h = fnv1a_step_u32(h, out);
    if ((i + 1) % CHUNK == 0) {
      printf("%" PRIu64 " %" PRIu64 " %016" PRIx64 "\n", chunk_idx++, (uint64_t)CHUNK, h);
      h = UINT64_C(0xcbf29ce484222325);
    }
  }
}

int main(int argc, char **argv) {
  if (strcmp(gnu_get_libc_version(), "2.39") != 0) {
    fprintf(stderr, "requires glibc 2.39, got %s\n", gnu_get_libc_version());
    return 1;
  }
  if (getenv("GLIBC_TUNABLES") != NULL) {
    fprintf(stderr, "unset GLIBC_TUNABLES before generating vectors\n");
    return 1;
  }
  printf("# Host glibc expf/logf/atanf vectors for spyres_math::glibc (#172)\n");
  printf("# generator: gen_glibc_flt32_vectors.c (gcc -O0 -fno-builtin -ffp-contract=off)\n");
  printf("# host: x86_64 Linux, %s\n", argc > 1 ? argv[1] : gnu_get_libc_version());
  printf("# glibc_version: %s (stable)\n", gnu_get_libc_version());
  printf("# cpu_path: FMA+AVX2 (ifunc selects __expf_fma, __logf_fma; baseline SSE atanf)\n");
  printf("# symbols: expf@GLIBC_2.27, logf@GLIBC_2.27, atanf@GLIBC_2.2.5\n");
  printf("# seed: 0x%016" PRIx64 "\n", SEED);
  printf("# count: %" PRIu64 "\n", (uint64_t)COUNT);
  printf("# chunk: %" PRIu64 "\n", (uint64_t)CHUNK);
  printf("# explicit_stream: %" PRIu64 "\n", (uint64_t)EXPLICIT);
  printf("# format_explicit: <input_hex8> <output_hex8>\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");
  emit("expf", expf, expf_input);
  emit("logf", logf, logf_input);
  emit("atanf", atanf, atanf_input);
  return 0;
}
