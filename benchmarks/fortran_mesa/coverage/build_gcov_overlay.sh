#!/usr/bin/env bash
# Build an instrumented coverage overlay of MESA 26.4.1 without modifying the
# pristine MESA installation.
#
# Usage:
#   build_gcov_overlay.sh
#
# Environment variables:
#   MESA_DIR            Pristine built MESA 26.4.1 tree (required)
#   GCOV_OVERLAY        Destination overlay directory (required; OVERLAY_DIR alias)
#   MESASDK_ROOT        MESA SDK root (required)
#   MESA_SYSDEPS_DIR    Optional user-space sysdeps root
#   GCOV_BUILD_JOBS     Parallel make jobs for parallel MESA packages (default: 4)
#   GCOV_PROFILE_UPDATE Counter update mode: single|atomic|prefer-atomic (default: single)
#   OMP_NUM_THREADS     OpenMP threads during build (default: 4)
set -euo pipefail

MESA_DIR="${MESA_DIR:?set MESA_DIR to a built pristine MESA 26.4.1 tree}"
OVERLAY_DIR="${OVERLAY_DIR:-${GCOV_OVERLAY:-}}"
: "${OVERLAY_DIR:?set GCOV_OVERLAY (or OVERLAY_DIR) to the destination overlay directory}"
MESASDK_ROOT="${MESASDK_ROOT:?set MESASDK_ROOT to the MESA SDK root}"
SYSDEPS_DIR="${MESA_SYSDEPS_DIR:-}"
JOBS="${GCOV_BUILD_JOBS:-4}"
GCOV_PROFILE_UPDATE="${GCOV_PROFILE_UPDATE:-single}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
unset DISPLAY || true

case "$GCOV_PROFILE_UPDATE" in
    single|atomic|prefer-atomic) ;;
    *)
        echo "ERROR: invalid GCOV_PROFILE_UPDATE=$GCOV_PROFILE_UPDATE (expected single|atomic|prefer-atomic)" >&2
        exit 2
        ;;
esac

if [ ! -d "$MESA_DIR/utils" ] || [ ! -d "$MESA_DIR/lib" ]; then
    echo "ERROR: MESA_DIR is missing utils/ or lib/: $MESA_DIR" >&2
    exit 2
fi

MESA_REAL="$(realpath "$MESA_DIR")"
OV_PARENT="$(dirname "$OVERLAY_DIR")"
mkdir -p "$OV_PARENT"
OV_REAL="$(realpath "$OV_PARENT")/$(basename "$OVERLAY_DIR")"

if [ "$MESA_REAL" = "$OV_REAL" ]; then
    echo "ERROR: OVERLAY_DIR must not point at MESA_DIR ($MESA_REAL)" >&2
    exit 2
fi

if [ -e "$OVERLAY_DIR" ]; then
    echo "ERROR: refusing to overwrite existing overlay $OVERLAY_DIR; remove it first" >&2
    exit 2
fi

if [ -n "$SYSDEPS_DIR" ] && [ -d "$SYSDEPS_DIR" ]; then
    export PATH="$SYSDEPS_DIR/bin:$SYSDEPS_DIR/usr/bin:$PATH"
    export LIBRARY_PATH="$SYSDEPS_DIR/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export CPATH="$SYSDEPS_DIR/usr/include:$SYSDEPS_DIR/usr/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
fi

export MESASDK_ROOT
set +u
MANPATH="${MANPATH:-}"
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
set -u

PRISTINE_MESA_DIR="$MESA_DIR"
BEFORE_HASHES="$(sha256sum \
    "$PRISTINE_MESA_DIR/utils/makefile_header" \
    "$PRISTINE_MESA_DIR/lib/libstar.a" \
    "$PRISTINE_MESA_DIR/lib/libbinary.a" \
    "$PRISTINE_MESA_DIR/lib/libastero.a")"
echo "=== Pristine SHA-256 (BEFORE) ==="
echo "$BEFORE_HASHES"

# Exact dependency order from MESA ./install (excluding test/data rebuilds).
PACKAGES=(
    const utils math mtx auto_diff forum num interp_1d interp_2d
    chem colors eos kap rates neu net ionization atm turb
    sample star_data gyre adipls star binary astero
)

SERIAL_PACKAGES=" utils atm turb sample star_data adipls "

mkdir -p "$OVERLAY_DIR/lib" "$OVERLAY_DIR/include" "$OVERLAY_DIR/.build_gcda"
touch "$OVERLAY_DIR/.spyres_gcov_overlay"

echo "=== Populating overlay directory at $OVERLAY_DIR ==="
for entry in "$MESA_DIR"/*; do
    [ -e "$entry" ] || continue
    name="$(basename "$entry")"
    case "$name" in
        lib|include|build.log|testhub.yml|install|clean)
            continue
            ;;
        const|utils|math|mtx|auto_diff|forum|num|interp_1d|interp_2d|chem|colors|eos|kap|rates|neu|net|ionization|atm|turb|sample|star_data|gyre|adipls|star|binary|astero)
            mkdir -p "$OVERLAY_DIR/$name"
            for sub in "$entry"/*; do
                [ -e "$sub" ] || continue
                subname="$(basename "$sub")"
                case "$name:$subname" in
                    star:test_suite|star:dev_cases_TDC_Pulsation|\
                    binary:test_suite|\
                    astero:test_suite|\
                    eos:eosCMS_data|eos:eosCMS_data.tar.xz|eos:eosCMS_builder|\
                    eos:eosDT_data|eos:eosDT_data.tar.xz|eos:eosDT_builder|\
                    eos:eosFreeEOS_data|eos:eosFreeEOS_data.tar.xz|eos:eosFreeEOS_builder|\
                    eos:eosION_OFFSET_data|eos:helm_table.dat.xz|\
                    kap:data|kap:kap_data.tar.xz|kap:kapcn_data.txz|kap:AESOPUS_AGSS09.h5|kap:preprocessor|\
                    atm:atm_data|atm:preprocessor|\
                    chem:data|chem:preprocessor|\
                    ionization:ionization_data|ionization:preprocessor|\
                    gyre:gyre-8.1.tar.gz|\
                    forum:forum-1.0.4.tar.gz|\
                    adipls:adipls_tar_files)
                        ln -s "$sub" "$OVERLAY_DIR/$name/$subname"
                        ;;
                    *)
                        cp -a "$sub" "$OVERLAY_DIR/$name/$subname"
                        ;;
                esac
            done
            ;;
        help|each_package_do|release|touch)
            cp -a "$entry" "$OVERLAY_DIR/$name"
            ;;
        *)
            ln -s "$entry" "$OVERLAY_DIR/$name"
            ;;
    esac
done

# Guard against running ./install on the overlay with symlinked data/.
cat > "$OVERLAY_DIR/install" <<'GUARD'
#!/usr/bin/env bash
echo "ERROR: do not run ./install inside the coverage overlay (data/ is symlinked)" >&2
exit 2
GUARD
chmod +x "$OVERLAY_DIR/install"

echo "=== Cleaning copied build objects and patching coverage flags (profile-update=$GCOV_PROFILE_UPDATE) ==="
python3 - "$OVERLAY_DIR" "$GCOV_PROFILE_UPDATE" <<'PY'
import pathlib
import sys

ov = pathlib.Path(sys.argv[1]).resolve()
update_mode = sys.argv[2]
if not (ov / ".spyres_gcov_overlay").is_file():
    raise SystemExit(f"refusing: missing .spyres_gcov_overlay in {ov}")

pkgs = [
    "const", "utils", "math", "mtx", "auto_diff", "forum", "num",
    "interp_1d", "interp_2d", "chem", "colors", "eos", "kap", "rates",
    "neu", "net", "ionization", "atm", "turb", "sample", "star_data",
    "gyre", "adipls", "star", "binary", "astero",
]
drop_suffixes = (".o", ".mod", ".smod", ".a", ".so", ".gcno", ".gcda")
for pkg in pkgs:
    mk = ov / pkg / "make"
    if mk.is_dir():
        for p in mk.iterdir():
            if p.is_file() and (p.suffix in drop_suffixes or p.name in {".depend", "ofiles_blstio.f"}):
                p.unlink()
    tst_mk = ov / pkg / "test" / "make"
    if tst_mk.is_dir():
        for p in tst_mk.iterdir():
            if p.is_file() and (p.suffix in drop_suffixes or p.name == ".depend"):
                p.unlink()

for bdir in (ov / "gyre" / "gyre" / "build", ov / "forum" / "forum" / "build"):
    if bdir.is_dir():
        for p in bdir.iterdir():
            if p.is_file() and (
                p.suffix in (*drop_suffixes, ".f90", ".anc", ".dpp", ".dep")
                or p.name == "test_gyre_mesa"
            ):
                p.unlink()
        dep = bdir / ".depend"
        if dep.is_dir():
            for p in dep.iterdir():
                if p.is_file():
                    p.unlink()
    parent = bdir.parent
    for sub in ("lib", "include", "bin"):
        sd = parent / sub
        if sd.is_dir():
            for p in sd.rglob("*"):
                if p.is_file():
                    p.unlink()

for p in (ov / "adipls" / "adipack.c").rglob("*.x"):
    if p.is_file():
        p.unlink()
for p in (ov / "sample" / "test", ov / "sample" / "eoscorr"):
    if p.is_file():
        p.unlink()

def replace_exact(path: pathlib.Path, old: str, new: str, count: int) -> None:
    text = path.read_text(encoding="utf-8")
    n = text.count(old)
    if n != count:
        raise SystemExit(f"{path}: expected {count} occurrences of {old!r}, found {n}")
    path.write_text(text.replace(old, new), encoding="utf-8")

cov_fc = f"-fprofile-arcs -ftest-coverage -fprofile-update={update_mode}"

# 1. utils/makefile_header
mh = ov / "utils" / "makefile_header"
replace_exact(
    mh,
    "FCbasic = -Wno-uninitialized -fno-range-check -fmax-errors=7 -fdiagnostics-color $(SPECIAL_FC_FLAGS) $(FCbasic2)",
    f"SPECIAL_FC_FLAGS := ${{SPECIAL_FC_FLAGS}} {cov_fc}\n"
    "FCbasic = -Wno-uninitialized -fno-range-check -fmax-errors=7 -fdiagnostics-color $(SPECIAL_FC_FLAGS) $(FCbasic2)",
    1,
)
replace_exact(
    mh,
    "   LIB_FLAGS =\n   LIBS =\nendif",
    "   LIB_FLAGS =\n   LIBS =\n   LD_FLAGS = --coverage\nendif",
    1,
)
replace_exact(
    mh,
    "LOADER = $(FC)\n",
    "LOADER = $(FC) --coverage\n",
    1,
)

# 2. adipls/make/makefile_adipls & makefile_adiajobs
mk_adi = ov / "adipls" / "make" / "makefile_adipls"
replace_exact(
    mk_adi,
    "COMPILE_CMD = $(FC) -std=legacy\n",
    f"COMPILE_CMD = $(FC) -std=legacy {cov_fc}\n",
    1,
)
replace_exact(
    mk_adi,
    "$(COMPILE_CMD) -w -o $(PROG) $(PROG_OBJS) $(LIB)",
    "$(COMPILE_CMD) --coverage -w -o $(PROG) $(PROG_OBJS) $(LIB)",
    2,
)

mk_adj = ov / "adipls" / "make" / "makefile_adiajobs"
replace_exact(
    mk_adj,
    "COMPILE_CMD = $(FC) -std=legacy\n",
    f"COMPILE_CMD = $(FC) -std=legacy {cov_fc}\n",
    1,
)
replace_exact(
    mk_adj,
    "$(COMPILE_CMD) -w -o $@ $(OBJS)",
    "$(COMPILE_CMD) --coverage -w -o $@ $(OBJS)",
    2,
)

# 3. gyre/gyre/build/Make.inc and forum/forum/build/Make.inc
# Watch -fsyntax-only rule: attach coverage flags ONLY to real compilation & LDFLAGS.
for rel in ("gyre/gyre/build/Make.inc", "forum/forum/build/Make.inc"):
    inc = ov / rel
    replace_exact(
        inc,
        "%.o : $(DEPEND_DIR)/%.anc\n\t@echo FC $*\n\t@$(FC) $(FFLAGS) -c $*.f90\n",
        f"COV_FFLAGS := {cov_fc}\n\n"
        "%.o : $(DEPEND_DIR)/%.anc\n\t@echo FC $*\n\t@$(FC) $(FFLAGS) $(COV_FFLAGS) -c $*.f90\n",
        1,
    )
    replace_exact(
        inc,
        "  LDFLAGS += -Wl,--no-warn-execstack\n",
        "  LDFLAGS += -Wl,--no-warn-execstack --coverage\n",
        1,
    )
PY

export MESA_DIR="$OVERLAY_DIR"
export GCOV_PREFIX="$OVERLAY_DIR/.build_gcda"
export GCOV_PREFIX_STRIP=0

BUILD_START="$(date +%s)"
echo "=== Building 26 instrumented packages (JOBS=$JOBS) ==="
for pkg in "${PACKAGES[@]}"; do
    if [[ "$SERIAL_PACKAGES" == *" $pkg "* ]]; then
        pkg_jobs=1
    else
        pkg_jobs="$JOBS"
    fi
    echo "--- Building $pkg (-j$pkg_jobs) ---"
    # Keep MESA_DIR out of make CLI args so relative ../.. preserves gyre/make paths.
    make -C "$OVERLAY_DIR/$pkg/make" -j"$pkg_jobs"
    make -C "$OVERLAY_DIR/$pkg/make" install
done
BUILD_END="$(date +%s)"
BUILD_S="$((BUILD_END - BUILD_START))"
echo "=== Build finished in ${BUILD_S}s ==="

python3 - "$PRISTINE_MESA_DIR" "$OVERLAY_DIR" "$BUILD_S" "$BEFORE_HASHES" "$GCOV_PROFILE_UPDATE" <<'PY'
import hashlib
import json
import pathlib
import shutil
import sys

mesa_dir = pathlib.Path(sys.argv[1])
ov = pathlib.Path(sys.argv[2])
build_s = int(sys.argv[3])
before_lines = sys.argv[4].strip().splitlines()
update_mode = sys.argv[5]

build_gcda = ov / ".build_gcda"
if build_gcda.exists():
    shutil.rmtree(build_gcda)

leaked_gcda = list(ov.rglob("*.gcda"))
if leaked_gcda:
    raise SystemExit(f"ERROR: unexpected .gcda files inside overlay: {leaked_gcda[:5]}")

pkgs = [
    "const", "utils", "math", "mtx", "auto_diff", "forum", "num",
    "interp_1d", "interp_2d", "chem", "colors", "eos", "kap", "rates",
    "neu", "net", "ionization", "atm", "turb", "sample", "star_data",
    "gyre", "adipls", "star", "binary", "astero",
]
gcno_counts = {}
for pkg in pkgs:
    gcno_counts[pkg] = len(list((ov / pkg).rglob("*.gcno")))

libs = sorted(p.name for p in (ov / "lib").glob("lib*.a"))
if len(libs) != 26:
    raise SystemExit(f"ERROR: expected 26 static archives in {ov}/lib, found {len(libs)}: {libs}")

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

before_map = {}
for line in before_lines:
    digest, fpath = line.split(None, 1)
    before_map[fpath] = digest

after_map = {
    fpath: sha256(pathlib.Path(fpath))
    for fpath in before_map
}
mismatches = [k for k in before_map if before_map[k] != after_map[k]]
if mismatches:
    raise SystemExit(f"ERROR: pristine tree hashes changed: {mismatches}")

summary = {
    "build_s": build_s,
    "libs_count": len(libs),
    "gcno_counts": gcno_counts,
    "total_gcno": sum(gcno_counts.values()),
    "profile_update": update_mode,
    "pristine_sha256_before": before_map,
    "pristine_sha256_after": after_map,
    "pristine_unchanged": True,
}
(ov / "gcov_build_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
