/*
 * LD_PRELOAD tap for the ADIPLS short-summary records (#171).
 *
 * sigout (adipls/adipack.c/adipls/sigout.c.d.f:363-366) writes the arrays
 * ssmmod(7) and ssummm(7) to unit idsssm. setssm sets words 1-6 of both
 * (setssm.n.d.f); word 7 is never set, and sigout's locals are not saved, so
 * the record carries whatever the stack slot held. This tap interposes
 * libgfortran's _gfortran_transfer_array_write, and for every array written
 * from sigout.c.d.f it appends one line to $SSM_TAP_FILE:
 *
 *   <seq> <line> <unit> <n> <word 1 hex> ... <word n hex> <base address>
 *
 * then calls the real routine, so the run's own files are unchanged. The tap
 * only runs in frames below sigout's, so it cannot change the contents of
 * sigout's own frame.
 *
 * The descriptor layout is gfortran >= 8 (MESA SDK x86_64-linux-26.6.1,
 * GNU Fortran 15.2.0).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t flags;
    int32_t unit;
    const char *filename;
    int32_t line;
} st_common_head;

typedef struct {
    size_t elem_len;
    int version;
    signed char rank;
    signed char type;
    signed short attribute;
} gfc_dtype;

typedef struct {
    ptrdiff_t stride;
    ptrdiff_t lbound;
    ptrdiff_t ubound;
} gfc_dim;

typedef struct {
    void *base_addr;
    size_t offset;
    gfc_dtype dtype;
    ptrdiff_t span;
    gfc_dim dim[1];
} gfc_array1;

typedef void (*real_fn)(void *, void *, int, size_t);

static long seq = 0;

void _gfortran_transfer_array_write(void *dtp, void *desc, int kind,
                                    size_t charlen) {
    static real_fn real = NULL;
    if (real == NULL) {
        real = (real_fn)dlsym(RTLD_NEXT, "_gfortran_transfer_array_write");
    }
    const st_common_head *c = (const st_common_head *)dtp;
    const gfc_array1 *a = (const gfc_array1 *)desc;
    if (c->filename != NULL && strstr(c->filename, "sigout.c.d.f") != NULL &&
        a->dtype.rank == 1 && a->dtype.elem_len == 8) {
        const char *path = getenv("SSM_TAP_FILE");
        FILE *f = fopen(path ? path : "ssm_tap.txt", "a");
        if (f != NULL) {
            ptrdiff_t n = a->dim[0].ubound - a->dim[0].lbound + 1;
            const char *p = (const char *)a->base_addr;
            fprintf(f, "%ld %d %d %td", ++seq, c->line, c->unit, n);
            for (ptrdiff_t i = 0; i < n; i++) {
                uint64_t w;
                memcpy(&w, p + i * a->dim[0].stride * 8, 8);
                fprintf(f, " %016llx", (unsigned long long)w);
            }
            fprintf(f, " %p\n", a->base_addr);
            fclose(f);
        }
    }
    real(dtp, desc, kind, charlen);
}
