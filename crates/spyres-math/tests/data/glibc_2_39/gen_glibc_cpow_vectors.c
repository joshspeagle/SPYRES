// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc's `sincos`, `log1p`, `clog`, `cexp` and `cpow` on a
// fixed set of inputs, for `crates/spyres-math/tests/math/glibc_cpow_vectors.rs`
// (#1301).
//
// The vectors are the expected values for `spyres_math::glibc::{sincos,
// log1p, clog, cexp, cpow}`, a transcription of glibc 2.39's `__sincos_fma`,
// `__log1p_fma` and the baseline `clog`, `cexp` and `cpow` (the last three
// call the first two, `exp`, `log`, `atan2` and `hypot`). They must be
// generated on x86_64 Linux with glibc 2.39 on a CPU with FMA and AVX2, where
// glibc's ifunc selects those variants
// (`sysdeps/x86_64/fpu/multiarch/ifunc-fma4.h`); the program refuses to run
// anywhere else, and with `GLIBC_TUNABLES` set, since that can mask CPU
// features from the resolver.
//
// Output:
//   * `[<fn>:explicit]`: one line per input, the input words then the output
//     words as `<hex16>` (`log1p`: `x out`; `sincos`: `x sin cos`; `clog` and
//     `cexp`: `re im out_re out_im`; `cpow`: `xre xim cre cim out_re out_im`):
//     the edge cases below, then the first `EXPLICIT` inputs of the stream.
//   * `[<fn>:digest]`: for each chunk of `CHUNK` consecutive stream inputs,
//     `<chunk_index> <count> <fnv1a64_hex16>`, the FNV-1a 64 digest of the
//     outputs' little-endian bit patterns (all output words of an input, in
//     order), for `COUNT` inputs in total.
// The input stream is SplitMix64 from `SEED`, eight draws per element for every
// function, mapped to input classes by index (`in1()`, `log1p_in()`,
// `cin()`); the Rust test regenerates it from the same seed.
//
// Build and run (no optimisation, `-fno-builtin`, no contraction, calls
// through volatile pointers, so nothing is folded at compile time or
// inlined):
//   gcc -O0 -fno-builtin -ffp-contract=off -o gen_glibc_cpow_vectors gen_glibc_cpow_vectors.c -lm
//   ./gen_glibc_cpow_vectors "$(ldd --version | head -n 1)" > glibc_cpow_vectors.txt
#define _GNU_SOURCE
#include <complex.h>
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000001302)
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

// Region boundaries of the glibc routines (the `k` limits of `s_sin.c`,
// `s_log1p.c`, `s_clog_template.c`, `s_cexp_template.c`) and a few round
// values.
static const uint64_t TH[] = {
    UINT64_C(0x3fc020c49ba5e354), UINT64_C(0x3feb60008637bd06),
    UINT64_C(0x400368fd9fd36f7e), UINT64_C(0x419921fb38000000),
    UINT64_C(0x3e40000000000000), UINT64_C(0x3e50000000000000),
    UINT64_C(0x0010000000000000), UINT64_C(0x0020000000000000),
    UINT64_C(0x3c90000000000000), UINT64_C(0x3ca0000000000000),
    UINT64_C(0x3cb0000000000000), UINT64_C(0x3e20000000000000),
    UINT64_C(0x3fe0000000000000), UINT64_C(0x3ff0000000000000),
    UINT64_C(0x4000000000000000), UINT64_C(0x3fda827a00000000),
    UINT64_C(0xbfd2bec300000000), UINT64_C(0x4340000000000000),
    UINT64_C(0x4086280000000000), UINT64_C(0x408633ce8fb9f87e),
    UINT64_C(0x7fdfffffffffffff), UINT64_C(0x7fefffffffffffff),
    UINT64_C(0x3fe6a09e667f3bcd), UINT64_C(0x3ff6a09e667f3bcd),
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

// Scalar input class `c % 12`; `u` supplies sign and mantissa, `e` the
// exponent.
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

// `u * 2^-53` for the top 53 bits of `u`: a uniform value in [0, 1).
static double unit(uint64_t u) { return (double)(u >> 11) * 0x1p-53; }

// `log1p` input for stream index `i`: every fourth input is near `2^m - 1` or
// `-(1 - 2^-j)`, where `1 + x` has all-zero high mantissa bits.
static uint64_t log1p_in(uint64_t i, const uint64_t *u) {
  if (i % 4 != 0) return in1(i, u[0], u[1]);
  volatile double base;
  if (u[0] & 1) {
    int64_t m = (int64_t)(u[1] % 130) - 62;
    base = dbl((uint64_t)(1023 + m) << 52) - 1.0;
  } else {
    int64_t j = (int64_t)((u[1] / 130) % 53) + 1;
    base = -(1.0 - dbl((uint64_t)(1023 - j) << 52));
  }
  return bits(base) + (u[2] % 81) - 40;
}

// Complex input `(re, im)` for stream index `i` from draws `u[0..4]`.
static void cin(uint64_t i, const uint64_t *u, uint64_t *re, uint64_t *im) {
  uint64_t sg = u[0] & SIGN, sg2 = u[1] & SIGN;
  switch (i % 10) {
    case 0:
    case 1:
      *re = in1(i, u[0], u[1]);
      *im = in1(i + 1 + u[3] % 11, u[2], u[3]);
      break;
    case 2: {
      volatile double a = unit(u[0]) * 8.0 - 4.0, b = unit(u[1]) * 8.0 - 4.0;
      *re = bits(a);
      *im = bits(b);
      break;
    }
    case 3:  // |z| near 1
      *re = sg | ((0x3fe + u[1] % 2) << 52) | (u[2] & MANT);
      *im = sg2 | ((0x3fb + u[3] % 5) << 52) | (u[2] >> 12);
      break;
    case 4:  // re in [0.5, 1), im in [0.25, 1)
      *re = sg | (UINT64_C(0x3fe) << 52) | (u[2] & MANT);
      *im = sg2 | ((0x3fd + u[3] % 2) << 52) | (u[3] >> 12);
      break;
    case 5: {
      volatile double a = (unit(u[0]) - 0.5) * 1500.0;
      *re = bits(a);
      *im = in1(i + u[3] % 12, u[2], u[3]);
      break;
    }
    case 6:  // 1 + frac, with a small imaginary part
      *re = sg | (UINT64_C(0x3ff) << 52) | (u[2] & MANT);
      *im = sg2 | ((0x3b0 + u[3] % 0x50) << 52) | (u[3] >> 12);
      break;
    case 7: {  // tiny (subnormal / near DBL_MIN) or huge magnitudes
      uint64_t e1 = (u[1] & 1) ? u[2] % 60 : 0x7fe - u[2] % 60;
      uint64_t e2 = (u[1] & 2) ? u[3] % 60 : 0x7fe - u[3] % 60;
      *re = sg | (e1 << 52) | (u[0] >> 12);
      *im = sg2 | (e2 << 52) | (u[2] >> 12);
      break;
    }
    case 8: {
      volatile double b = unit(u[3]) * 20.0 - 10.0;
      *re = in1(i + u[2] % 12, u[0], u[1]);
      *im = bits(b);
      break;
    }
    default: {
      static const uint64_t E[] = {
          UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
          UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000),
          UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
          UINT64_C(0x7ff8000000000013), UINT64_C(0xfff8000000000013),
          UINT64_C(0x7ff0000000000001), UINT64_C(0x7fefffffffffffff),
          UINT64_C(0x0000000000000001), UINT64_C(0x4008000000000000),
      };
      *re = E[u[0] % 12];
      *im = E[u[1] % 12];
      break;
    }
  }
}

// `cpow` exponent `(re, im)`: mostly small, as in a Fortran `**` with a
// non-integer complex power, with a general complex class every third input.
static void cexpo(uint64_t i, const uint64_t *u, uint64_t *re, uint64_t *im) {
  if (i % 3 == 0) {
    cin(i + 2, u, re, im);
  } else {
    volatile double a = unit(u[0]) * 20.0 - 10.0, b = unit(u[1]) * 20.0 - 10.0;
    *re = bits(a);
    *im = bits(b);
  }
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
    UINT64_C(0x4086280000000000), UINT64_C(0x4086280000000001),
    UINT64_C(0x408633ce8fb9f87e), UINT64_C(0xc0874910d52d3052),
    UINT64_C(0x3fda827a00000000), UINT64_C(0x3fda827a00000001),
    UINT64_C(0x3e20000000000000), UINT64_C(0x3c90000000000000),
    UINT64_C(0x7fdfffffffffffff), UINT64_C(0x0020000000000000),
    UINT64_C(0x3fe6a09e667f3bcd), UINT64_C(0x3ff6a09e667f3bcd),
    UINT64_C(0x3cb0000000000000), UINT64_C(0x3ca0000000000000),
    UINT64_C(0x3fb999999999999a), UINT64_C(0x4008000000000000),
};
#define N_EDGE (sizeof EDGE / sizeof EDGE[0])

// The reduced edge set for `cpow`, whose rows are `N_EDGE_P^4`.
static const uint64_t EDGE_P[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x3ff0000000000000), UINT64_C(0xc004000000000000),
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
    UINT64_C(0x7ff8000000000013), UINT64_C(0xfff0000000000001),
    UINT64_C(0xffefffffffffffff),
};
#define N_EDGE_P (sizeof EDGE_P / sizeof EDGE_P[0])

typedef double (*fn1_t)(double);
typedef void (*sincos_t)(double, double *, double *);
typedef double complex (*cfn1_t)(double complex);
typedef double complex (*cfn2_t)(double complex, double complex);
static fn1_t volatile fn_log1p = log1p;
static sincos_t volatile fn_sincos = sincos;
static cfn1_t volatile fn_clog = clog;
static cfn1_t volatile fn_cexp = cexp;
static cfn2_t volatile fn_cpow = cpow;

static double complex mk(uint64_t re, uint64_t im) {
  double complex z;
  double p[2] = {dbl(re), dbl(im)};
  memcpy(&z, p, sizeof z);
  return z;
}
static double cre(double complex z) {
  double p[2];
  memcpy(p, &z, sizeof p);
  return p[0];
}
static double cim(double complex z) {
  double p[2];
  memcpy(p, &z, sizeof p);
  return p[1];
}

static uint64_t fnv(uint64_t h, uint64_t y) {
  for (int k = 0; k < 8; k++) {
    h ^= (y >> (8 * k)) & 0xff;
    h *= UINT64_C(0x100000001b3);
  }
  return h;
}

#define H16 "%016" PRIX64
// One element of each function: output words into `out`, returning their
// count; inputs words (for the explicit rows) into `in`.
static int eval_log1p(uint64_t x, uint64_t *out) {
  out[0] = bits(fn_log1p(dbl(x)));
  return 1;
}
static int eval_sincos(uint64_t x, uint64_t *out) {
  double s, c;
  fn_sincos(dbl(x), &s, &c);
  out[0] = bits(s);
  out[1] = bits(c);
  return 2;
}
static int eval_clog(uint64_t re, uint64_t im, uint64_t *out) {
  double complex z = fn_clog(mk(re, im));
  out[0] = bits(cre(z));
  out[1] = bits(cim(z));
  return 2;
}
static int eval_cexp(uint64_t re, uint64_t im, uint64_t *out) {
  double complex z = fn_cexp(mk(re, im));
  out[0] = bits(cre(z));
  out[1] = bits(cim(z));
  return 2;
}
static int eval_cpow(const uint64_t *in, uint64_t *out) {
  double complex z = fn_cpow(mk(in[0], in[1]), mk(in[2], in[3]));
  out[0] = bits(cre(z));
  out[1] = bits(cim(z));
  return 2;
}

// Stream element `i`: the eight draws, then the function's inputs `in[]` (1,
// 2 or 4 words).
static int stream_in(int kind, uint64_t i, uint64_t *in) {
  uint64_t u[8];
  for (int k = 0; k < 8; k++) u[k] = splitmix64();
  switch (kind) {
    case 0: in[0] = log1p_in(i, u); return 1;
    case 1: in[0] = in1(i, u[0], u[1]); return 1;
    case 2:
    case 3: cin(i, u, &in[0], &in[1]); return 2;
    default:
      cin(i, u, &in[0], &in[1]);
      cexpo(i, u + 4, &in[2], &in[3]);
      return 4;
  }
}

static int eval(int kind, const uint64_t *in, uint64_t *out) {
  switch (kind) {
    case 0: return eval_log1p(in[0], out);
    case 1: return eval_sincos(in[0], out);
    case 2: return eval_clog(in[0], in[1], out);
    case 3: return eval_cexp(in[0], in[1], out);
    default: return eval_cpow(in, out);
  }
}

static void row(int kind, int nin, const uint64_t *in) {
  uint64_t out[2];
  int nout = eval(kind, in, out);
  for (int k = 0; k < nin; k++) printf(H16 " ", in[k]);
  for (int k = 0; k < nout; k++) printf(H16 "%c", out[k], k + 1 < nout ? ' ' : '\n');
}

static void section(const char *name, int kind) {
  uint64_t in[4];
  printf("[%s:explicit]\n", name);
  if (kind <= 1) {
    for (size_t a = 0; a < N_EDGE; a++) {
      in[0] = EDGE[a];
      row(kind, 1, in);
    }
  } else if (kind <= 3) {
    for (size_t a = 0; a < N_EDGE; a++)
      for (size_t b = 0; b < N_EDGE; b++) {
        in[0] = EDGE[a];
        in[1] = EDGE[b];
        row(kind, 2, in);
      }
  } else {
    for (size_t a = 0; a < N_EDGE_P; a++)
      for (size_t b = 0; b < N_EDGE_P; b++)
        for (size_t c = 0; c < N_EDGE_P; c++)
          for (size_t d = 0; d < N_EDGE_P; d++) {
            in[0] = EDGE_P[a];
            in[1] = EDGE_P[b];
            in[2] = EDGE_P[c];
            in[3] = EDGE_P[d];
            row(kind, 4, in);
          }
  }
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    int nin = stream_in(kind, i, in);
    row(kind, nin, in);
  }
  printf("[%s:digest]\n", name);
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t out[2];
    stream_in(kind, i, in);
    int nout = eval(kind, in, out);
    for (int k = 0; k < nout; k++) h = fnv(h, out[k]);
    if (i % CHUNK == CHUNK - 1)
      printf("%" PRIu64 " %d " H16 "\n", i / CHUNK, CHUNK, h);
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
  printf("# Host glibc sincos/log1p/clog/cexp/cpow vectors for spyres_math::glibc (#1301)\n");
  printf("# generator: gen_glibc_cpow_vectors.c (gcc -O0 -fno-builtin -ffp-contract=off)\n");
  printf("# host: x86_64 Linux, %s\n", argv[1]);
  printf("# glibc_version: %s (%s)\n", gnu_get_libc_version(),
         gnu_get_libc_release());
  printf("# cpu_path: FMA+AVX2 (ifunc selects __sincos_fma, __log1p_fma, __exp_fma, __log_fma, __ieee754_atan2_fma)\n");
  printf("# symbols: sincos@GLIBC_2.2.5, log1p@GLIBC_2.2.5, clog@GLIBC_2.2.5, cexp@GLIBC_2.2.5, cpow@GLIBC_2.2.5\n");
  printf("# seed: 0x%016" PRIX64 "\n", SEED);
  printf("# count: %d\n", COUNT);
  printf("# chunk: %d\n", CHUNK);
  printf("# explicit_stream: %d\n", EXPLICIT);
  printf("# format_explicit: <input words, hex16> <output words, hex16>\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");
  section("log1p", 0);
  section("sincos", 1);
  section("clog", 2);
  section("cexp", 3);
  section("cpow", 4);
  return 0;
}
