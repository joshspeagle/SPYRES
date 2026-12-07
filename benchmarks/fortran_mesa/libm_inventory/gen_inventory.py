#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inventory of the numeric library symbols the MESA 26.4.1 reference build imports (#1301).

Usage: gen_inventory.py --mesa-dir <MESA tree> --sdk-dir <MESA SDK> [--libm <libm.so.6>] --out <dir>

Method. Every object file in the build tree (850 loose `.o` files, which include the members of the `lib/*.a`
archives, plus any archive member without a loose object) is read with `objdump -r`; sites in objects that are
not members of a `lib/*.a` archive (adipls and star stand-alone programs, test drivers) are counted separately. A reference to a symbol from a code
section counts as one call site (`R_X86_64_PLT32`/`PC32`: direct call or tail jump) or one address-taken
reference (`GOTPCREL*`: function pointer or indirect call). Symbols defined inside the archives are dropped.
The remaining imports are classified by the export tables of the libraries the reference executables load
(host libm, SDK libgfortran, libquadmath, libcrmath, libcrlibm, BLAS, LAPACK, libgcc).
Writes imports_raw.tsv (one row per symbol and module). The hand-written SPYRES status columns in curated_status.tsv (one row per symbol; the script fails if a
symbol has no row or a row has no symbol) are merged into inventory.tsv, and gaps.tsv ranks the symbols whose
status is NO PORT or UNVERIFIED by call sites in the library archives.
"""
import argparse, collections, glob, os, re, subprocess, sys

def run(*a):
    return subprocess.run(a, capture_output=True, text=True, check=False).stdout

def exports(path, dynamic=True):
    args = ['nm', '-D', '--defined-only', path] if dynamic else ['nm', '--defined-only', '-g', path]
    out = set()
    for l in run(*args).splitlines():
        p = l.split()
        if len(p) >= 3 and p[-2] in 'TtWwiIVv':
            out.add(p[-1].split('@')[0])
    return out

NUM_GFORTRAN = re.compile(r'^_gfortran_(pow_|matmul_|dot_product|sum_|product_|maxval|minval|maxloc|minloc|'
                          r'norm2|random_|erf|bessel|mminloc|mmaxloc|sminloc|smaxloc)')
REALIO_GFORTRAN = re.compile(r'^_gfortran_(transfer_real|transfer_array|transfer_complex|st_set_nml_var)')
LAPACKISH = re.compile(r'^(d|z|s|c)(gb|ge|gt|po|pb|pt|sy|he|tr|lamch|lange|lacpy|laset|scal|axpy|dot|nrm2|gemm|gemv|trsm|trsv|copy|swap|iamax|asum|rot)[a-z0-9]*_$|^(dlamch|ilaenv|xerbla|lsame|idamax|dnrm2)_$')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesa-dir', required=True)
    ap.add_argument('--sdk-dir', required=True)
    ap.add_argument('--libm', default='/lib/x86_64-linux-gnu/libm.so.6')
    ap.add_argument('--out', required=True)
    ap.add_argument('--curated', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'curated_status.tsv'))
    a = ap.parse_args()
    M, S = a.mesa_dir, a.sdk_dir
    archives = sorted(glob.glob(f'{M}/lib/*.a'))
    members = collections.defaultdict(set)            # archive stem -> member names
    for ar in archives:
        members[os.path.basename(ar)[3:-2]].update(run('ar', 't', ar).split())
    objs = sorted(glob.glob(f'{M}/**/*.o', recursive=True))
    units = []                                        # (path, module, archived)
    seen = set()
    for o in objs:
        rel = os.path.relpath(o, M).split(os.sep)
        mod = rel[0]
        if mod in ('gyre', 'forum') and len(rel) > 1: mod = rel[0]
        arch = os.path.basename(o) in members.get(mod, set()) or (mod == 'gyre' and os.path.basename(o) in members.get('gyre_mesa', set()))
        scope = 'lib' if arch else ('preprocessor' if '/preprocessor/' in o else 'standalone')
        units.append((o, mod, scope)); seen.add((mod, os.path.basename(o)))
    # archive members with no loose object anywhere in the tree
    for ar in archives:
        stem = os.path.basename(ar)[3:-2]
        miss = [m for m in members[stem] if not any(os.path.basename(o) == m for o in objs)]
        if miss: units.append((ar, stem, 'lib'))
    defined = set(); sites = collections.defaultdict(lambda: {'lib': 0, 'standalone': 0, 'preprocessor': 0, 'objs': set()})
    for path, mod, scope in units:
        for l in run('nm', '--defined-only', path).splitlines():
            p = l.split()
            if len(p) == 3 and p[1] in 'TtDdBbRrWwVv': defined.add(p[2])
        member = None; sect = None
        for l in run('objdump', '-r', path).splitlines():
            m = re.match(r'^(\S+\.o):\s+file format', l)
            if m: member = m.group(1); continue
            m = re.match(r'^RELOCATION RECORDS FOR \[(.*)\]:', l)
            if m: sect = m.group(1); continue
            m = re.match(r'^[0-9a-f]+ (R_X86_64_\w+)\s+(\S+)', l)
            if m and sect and sect.startswith('.text'):
                typ, val = m.groups()
                sym = re.sub(r'[+-]0x[0-9a-f]+$', '', val)
                if sym.startswith('.'): continue
                rec = sites[(mod, sym)]
                if typ in ('R_X86_64_PLT32', 'R_X86_64_PC32') or typ.startswith('R_X86_64_GOTPCREL') or typ in ('R_X86_64_64', 'R_X86_64_32', 'R_X86_64_32S'):
                    rec[scope] += 1
                    rec['objs'].add(member or os.path.basename(path))
    libm = exports(a.libm)
    gfortran = exports(f'{S}/lib64/libgfortran.so.5')
    quad = exports(f'{S}/lib64/libquadmath.so.0')
    crm = exports(f'{S}/lib/libcrmath.so') | exports(f'{S}/lib/libcrlibm.so.0')
    blas = exports(f'{S}/math-slots/crmath/lib/libblas.so'); lap = exports(f'{S}/math-slots/crmath/lib/liblapack.so') | exports(f'{S}/math-slots/crmath/lib/liblapack95.so')
    gcc = set()
    for g in glob.glob(f'{S}/lib64/libgcc_s.so.1') + glob.glob(f'{S}/lib/gcc/*/*/libgcc.a'):
        gcc |= exports(g, dynamic=g.endswith('.so.1'))
    rows = []
    for (mod, sym), rec in sites.items():
        if sym in defined: continue
        if sym.startswith('__') and '_MOD_' in sym:
            cls = 'crmath' if sym.startswith('__crmath_MOD_') else ('mesa-internal' )
            if cls == 'mesa-internal': continue
        elif sym in libm: cls = 'libm'
        elif sym in quad: cls = 'libquadmath'
        elif sym in crm: cls = 'crmath'
        elif sym in gcc and re.match(r'^__(powi|mul|div|add|sub|neg|ext|trunc|float|fix|lt|le|gt|ge|eq|ne|unord|cmp)', sym): cls = 'libgcc-arith'
        elif sym in gfortran and NUM_GFORTRAN.match(sym): cls = 'libgfortran-num'
        elif sym in gfortran and REALIO_GFORTRAN.match(sym): cls = 'libgfortran-realio'
        elif sym in blas or sym in lap or LAPACKISH.match(sym): cls = 'blas-lapack'
        else: continue
        rows.append((cls, sym, mod, rec['lib'], rec['standalone'], rec['preprocessor'], len(rec['objs'])))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    os.makedirs(a.out, exist_ok=True)
    with open(f'{a.out}/imports_raw.tsv', 'w') as f:
        f.write('class\tsymbol\tmodule\tsites_in_lib_archives\tsites_standalone\tsites_preprocessor\tobjects\n')
        for r in rows: f.write('\t'.join(map(str, r)) + '\n')
    tot = collections.Counter()
    for r in rows: tot[(r[0], r[1])] += r[3] + r[4] + r[5]
    print(len(rows), 'rows', len(tot), 'symbols')
    print(collections.Counter(c for c, s in tot))
    # merge curated status
    cur = {}
    with open(a.curated) as f:
        hdr = f.readline().rstrip('\n').split('\t')
        for l in f:
            p = l.rstrip('\n').split('\t'); cur[p[0]] = dict(zip(hdr, p))
    agg = collections.OrderedDict()
    for cls, sym, mod, lib, sa, pp, nobj in rows:
        e = agg.setdefault(sym, {'class': cls, 'lib': 0, 'mods': collections.Counter(), 'sa': 0, 'pp': 0})
        e['lib'] += lib; e['sa'] += sa; e['pp'] += pp
        if lib: e['mods'][mod] += lib
    missing = sorted(set(agg) - set(cur)); extra = sorted(set(cur) - set(agg))
    if missing or extra:
        sys.exit(f'curated_status.tsv out of step: missing {missing}, unused {extra}')
    order = sorted(agg, key=lambda s: (agg[s]['class'], -agg[s]['lib'], s))
    with open(f'{a.out}/inventory.tsv', 'w') as f:
        f.write('class\tsymbol\tsites_in_lib_archives\tlib_sites_by_module\tsites_standalone\tsites_preprocessor\t'
                'spyres_implementation\tbit_exact_vs_linked_library\tevidence_or_gap\n')
        for s in order:
            e = agg[s]; c = cur[s]
            mods = ';'.join(f'{m}:{n}' for m, n in sorted(e['mods'].items(), key=lambda x: -x[1]))
            f.write('\t'.join([e['class'], s, str(e['lib']), mods, str(e['sa']), str(e['pp']),
                               c['spyres_implementation'], c['bit_exact_vs_linked_library'], c['evidence_or_gap']]) + '\n')
    gaps = [s for s in order if cur[s]['bit_exact_vs_linked_library'].startswith(('NO PORT', 'UNVERIFIED'))]
    gaps.sort(key=lambda s: (-agg[s]['lib'], s))
    with open(f'{a.out}/gaps.tsv', 'w') as f:
        f.write('rank\tsymbol\tclass\tsites_in_lib_archives\tlib_sites_by_module\tstatus\tnote\n')
        for i, s in enumerate(gaps, 1):
            e = agg[s]; c = cur[s]
            mods = ';'.join(f'{m}:{n}' for m, n in sorted(e['mods'].items(), key=lambda x: -x[1]))
            f.write(f"{i}\t{s}\t{e['class']}\t{e['lib']}\t{mods}\t{c['bit_exact_vs_linked_library'][:9]}\t{c['evidence_or_gap']}\n")
    print(len(agg), 'symbols in inventory.tsv;', len(gaps), 'gaps')

if __name__ == '__main__':
    main()
