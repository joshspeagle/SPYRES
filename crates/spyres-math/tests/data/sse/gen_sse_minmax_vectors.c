// SPDX-License-Identifier: GPL-3.0-or-later
// Records the results of the x86_64 SSE2 scalar instructions MAXSD, MINSD and
// ADDSD (destination = first operand, source = second operand) on every
// ordered pair of a set of edge values, for
// `crates/spyres-math/tests/math/sse_minmax_vectors.rs` (#1301).
//
// Build and run on x86_64 (the intrinsics compile to the single instruction):
//   gcc -O0 -o gen_sse_minmax_vectors gen_sse_minmax_vectors.c
//   ./gen_sse_minmax_vectors > sse_minmax_vectors.txt
#include <emmintrin.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const uint64_t V[] = {
    0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL,
    0x8000000000000001ULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL,
    0x4000000000000000ULL, 0xc000000000000000ULL, 0x7fefffffffffffffULL,
    0xffefffffffffffffULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
    0x7ff8000000000001ULL, 0xfff8000000000002ULL, 0x7ff0000000000003ULL,
    0xfff0000000000004ULL, 0x7ff8000000000000ULL, 0xfff8000000000000ULL,
};
#define N (sizeof V / sizeof V[0])

static double dbl(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static uint64_t bits(__m128d v) { double x = _mm_cvtsd_f64(v); uint64_t b; memcpy(&b, &x, 8); return b; }

int main(void) {
  printf("# MAXSD/MINSD/ADDSD dst,src on all ordered pairs; rows: <op> <dst> <src> <result>\n");
  printf("# host: x86_64, instruction executed through _mm_max_sd, _mm_min_sd, _mm_add_sd\n");
  for (size_t i = 0; i < N; i++)
    for (size_t j = 0; j < N; j++) {
      __m128d a = _mm_set_sd(dbl(V[i])), b = _mm_set_sd(dbl(V[j]));
      printf("maxsd %016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", V[i], V[j], bits(_mm_max_sd(a, b)));
      printf("minsd %016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", V[i], V[j], bits(_mm_min_sd(a, b)));
      printf("addsd %016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", V[i], V[j], bits(_mm_add_sd(a, b)));
    }
  return 0;
}
