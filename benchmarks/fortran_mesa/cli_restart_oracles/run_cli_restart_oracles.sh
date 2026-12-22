#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs real MESA 26.4.1 ./re restart sequences for star/make_brown_dwarf,
# star/make_planets, and binary/jdot_gr_check and captures the declared
# outputs plus a SHA-256 manifest with provenance headers (#586).
#
# Required env: MESA_DIR, MESASDK_ROOT, SCRATCH_DIR.
# Optional env: OUT_DIR (defaults to caller cwd).

set +u
# shellcheck disable=SC1091
source "${MESASDK_ROOT}/bin/mesasdk_init.sh"
set -euo pipefail

: "${MESA_DIR:?set MESA_DIR to a built MESA 26.4.1 checkout}"
: "${MESASDK_ROOT:?set MESASDK_ROOT to the MESA SDK root}"
: "${SCRATCH_DIR:?set SCRATCH_DIR to a scratch working directory}"

OUT_DIR="${OUT_DIR:-.}"
mkdir -p "${OUT_DIR}" "${SCRATCH_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
SCRATCH_DIR="$(cd "${SCRATCH_DIR}" && pwd)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
unset DISPLAY || true

copy_case() {
  local suite="$1"
  local name="$2"
  local dst="$3"
  python3 - "$MESA_DIR" "$suite" "$name" "$dst" <<'PY'
import pathlib, shutil, sys
mesa_dir, suite, name, dst = (
    pathlib.Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    pathlib.Path(sys.argv[4]),
)
src = mesa_dir / suite / "test_suite" / name
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(
    src,
    dst,
    ignore=shutil.ignore_patterns("photos", "LOGS*", "restart_photo", ".restart", "binary_history.data", "final.mod"),
)
if name == "make_planets":
    for stale in dst.glob("planet_*.mod"):
        stale.unlink()
PY
}

build_case() {
  local dir="$1"
  (
    cd "${dir}"
    make -C make MESA_DIR="${MESA_DIR}" > mk.log 2>&1
  )
}

set_max_model_number() {
  local inlist="$1"
  local val="$2"
  python3 - "$inlist" "$val" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
val = sys.argv[2]
txt = p.read_text(encoding="utf-8")
if val == "REMOVE":
    new_txt, n = re.subn(r"^[ \t]*max_model_number[ \t]*=[ \t]*\d+[ \t]*\n", "", txt, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"failed removing max_model_number in {p}")
else:
    if re.search(r"^[ \t]*max_model_number[ \t]*=", txt, flags=re.M):
        new_txt, n = re.subn(r"(^[ \t]*max_model_number[ \t]*=[ \t]*)\d+", rf"\g<1>{val}", txt, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"failed updating max_model_number in {p}")
    else:
        new_txt, n = re.subn(r"(^[ \t]*&controls[ \t]*\n)", rf"\1      max_model_number = {val}\n", txt, count=1, flags=re.M | re.I)
        if n != 1:
            raise SystemExit(f"failed inserting max_model_number in {p}")
p.write_text(new_txt, encoding="utf-8")
PY
}

run_interrupt() {
  local dir="$1"
  local log_name="$2"
  shift 2
  local rc=0
  (
    cd "${dir}"
    "$@" > "${log_name}" 2>&1
  ) || rc=$?
  echo "${rc}"
}

record_extra_profiles() {
  local scen_dir="$1"
  local log_dir="$2"
  local scenario="$3"
  local list_file="$4"
  python3 - "$scen_dir" "$log_dir" "$scenario" "$list_file" <<'PY'
import hashlib, pathlib, sys
scen_dir, log_dir, scenario, list_file = (
    pathlib.Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    pathlib.Path(sys.argv[4]),
)
d = scen_dir / log_dir
if not d.is_dir():
    raise SystemExit(0)
lines = []
for p in sorted(d.glob("profile*.data")):
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    rel = f"{log_dir}/{p.name}"
    lines.append(f"{scenario}\t{rel}\t{len(raw)}\t{h}\n")
if lines:
    with list_file.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)
PY
}

copy_declared() {
  local src_dir="$1"
  local dst_dir="$2"
  shift 2
  local rel
  for rel in "$@"; do
    if [ ! -f "${src_dir}/${rel}" ]; then
      echo "ERROR: missing expected output ${src_dir}/${rel}" >&2
      exit 1
    fi
    mkdir -p "${dst_dir}/$(dirname "${rel}")"
    cp "${src_dir}/${rel}" "${dst_dir}/${rel}"
  done
}

PROFILES_META="${SCRATCH_DIR}/profiles_sha256.tsv"
STATUS_META="${SCRATCH_DIR}/scenarios_status.tsv"
: > "${PROFILES_META}"
printf "scenario\tinterrupt_rc\tpremature_mod_exists\n" > "${STATUS_META}"

# 1. star/make_brown_dwarf
BD_BUILD="${SCRATCH_DIR}/build_make_brown_dwarf"
copy_case star make_brown_dwarf "${BD_BUILD}"
build_case "${BD_BUILD}"

# 1a. make_brown_dwarf_re1 (single interrupt at 100)
D="${SCRATCH_DIR}/make_brown_dwarf_re1"
copy_case star make_brown_dwarf "${D}"
cp "${BD_BUILD}/star" "${D}/star"
cp "${D}/inlist_make_brown_dwarf_header" "${D}/inlist"
cp "${D}/inlist_make_brown_dwarf" "${D}/inlist_make_brown_dwarf.orig"
set_max_model_number "${D}/inlist_make_brown_dwarf" 100
rc="$(run_interrupt "${D}" out_step1.txt ./star)"
test -f "${D}/photos/x100"
prem=false; [ -e "${D}/final.mod" ] && prem=true
printf "make_brown_dwarf_re1\t%s\t%s\n" "${rc}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist_make_brown_dwarf.orig" "${D}/inlist_make_brown_dwarf"
(cd "${D}" && ./re x100 > out_re1.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/make_brown_dwarf_re1" LOGS/history.data LOGS/profiles.index final.mod
record_extra_profiles "${D}" LOGS make_brown_dwarf_re1 "${PROFILES_META}"

# 1b. make_brown_dwarf_re2 (double interrupt at 100 and 200)
D="${SCRATCH_DIR}/make_brown_dwarf_re2"
copy_case star make_brown_dwarf "${D}"
cp "${BD_BUILD}/star" "${D}/star"
cp "${D}/inlist_make_brown_dwarf_header" "${D}/inlist"
cp "${D}/inlist_make_brown_dwarf" "${D}/inlist_make_brown_dwarf.orig"
set_max_model_number "${D}/inlist_make_brown_dwarf" 100
rc1="$(run_interrupt "${D}" out_step1.txt ./star)"
test -f "${D}/photos/x100"
set_max_model_number "${D}/inlist_make_brown_dwarf" 200
rc2="$(run_interrupt "${D}" out_step2.txt ./re x100)"
test -f "${D}/photos/x200"
prem=false; [ -e "${D}/final.mod" ] && prem=true
printf "make_brown_dwarf_re2\t%s,%s\t%s\n" "${rc1}" "${rc2}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist_make_brown_dwarf.orig" "${D}/inlist_make_brown_dwarf"
(cd "${D}" && ./re > out_re2.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/make_brown_dwarf_re2" LOGS/history.data LOGS/profiles.index final.mod
record_extra_profiles "${D}" LOGS make_brown_dwarf_re2 "${PROFILES_META}"

# 2. star/make_planets
MP_BUILD="${SCRATCH_DIR}/build_make_planets"
copy_case star make_planets "${MP_BUILD}"
build_case "${MP_BUILD}"

# 2a. make_planets_stage1_re1 (interrupt inside stage 1 at 50, then run stages 2 & 3)
D="${SCRATCH_DIR}/make_planets_stage1_re1"
copy_case star make_planets "${D}"
cp "${MP_BUILD}/star" "${D}/star"
cp "${D}/inlist_create_header" "${D}/inlist"
cp "${D}/inlist_create" "${D}/inlist_create.orig"
set_max_model_number "${D}/inlist_create" 50
rc="$(run_interrupt "${D}" out_s1_step1.txt ./star)"
test -f "${D}/photos/x050"
prem=false; [ -e "${D}/planet_create_0.9685_MJ_2.0_RJ.mod" ] && prem=true
printf "make_planets_stage1_re1\t%s\t%s\n" "${rc}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist_create.orig" "${D}/inlist_create"
(cd "${D}" && ./re x050 > out_s1_re1.txt 2>&1)
test -f "${D}/planet_create_0.9685_MJ_2.0_RJ.mod"
mkdir -p "${OUT_DIR}/make_planets_stage1_re1/stage1/LOGS"
cp "${D}/LOGS/history.data" "${OUT_DIR}/make_planets_stage1_re1/stage1/LOGS/history.data"
cp "${D}/LOGS/profiles.index" "${OUT_DIR}/make_planets_stage1_re1/stage1/LOGS/profiles.index"
cp "${D}/planet_create_0.9685_MJ_2.0_RJ.mod" "${OUT_DIR}/make_planets_stage1_re1/stage1/planet_create_0.9685_MJ_2.0_RJ.mod"
cp "${D}/inlist_core_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s2.txt 2>&1)
test -f "${D}/planet_core_1.0_MJ_10.0_ME_2.0_RJ.mod"
cp "${D}/inlist_evolve_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s3.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/make_planets_stage1_re1" LOGS/history.data LOGS/profiles.index planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod
record_extra_profiles "${D}" LOGS make_planets_stage1_re1 "${PROFILES_META}"

# 2b. make_planets_stage3_re1 (interrupt inside stage 3 at 100)
D="${SCRATCH_DIR}/make_planets_stage3_re1"
copy_case star make_planets "${D}"
cp "${MP_BUILD}/star" "${D}/star"
cp "${D}/inlist_create_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s1.txt 2>&1)
cp "${D}/inlist_core_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s2.txt 2>&1)
cp "${D}/inlist_evolve_header" "${D}/inlist"
cp "${D}/inlist_evolve" "${D}/inlist_evolve.orig"
set_max_model_number "${D}/inlist_evolve" 100
rc="$(run_interrupt "${D}" out_s3_step1.txt ./star)"
test -f "${D}/photos/x100"
prem=false; [ -e "${D}/planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod" ] && prem=true
printf "make_planets_stage3_re1\t%s\t%s\n" "${rc}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist_evolve.orig" "${D}/inlist_evolve"
(cd "${D}" && ./re x100 > out_s3_re1.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/make_planets_stage3_re1" LOGS/history.data LOGS/profiles.index planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod
record_extra_profiles "${D}" LOGS make_planets_stage3_re1 "${PROFILES_META}"

# 2c. make_planets_stage3_re2 (double interrupt inside stage 3 at 50 and 100)
D="${SCRATCH_DIR}/make_planets_stage3_re2"
copy_case star make_planets "${D}"
cp "${MP_BUILD}/star" "${D}/star"
cp "${D}/inlist_create_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s1.txt 2>&1)
cp "${D}/inlist_core_header" "${D}/inlist"
(cd "${D}" && ./rn1 > out_s2.txt 2>&1)
cp "${D}/inlist_evolve_header" "${D}/inlist"
cp "${D}/inlist_evolve" "${D}/inlist_evolve.orig"
set_max_model_number "${D}/inlist_evolve" 50
rc1="$(run_interrupt "${D}" out_s3_step1.txt ./star)"
test -f "${D}/photos/x050"
set_max_model_number "${D}/inlist_evolve" 100
rc2="$(run_interrupt "${D}" out_s3_step2.txt ./re x050)"
test -f "${D}/photos/x100"
prem=false; [ -e "${D}/planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod" ] && prem=true
printf "make_planets_stage3_re2\t%s,%s\t%s\n" "${rc1}" "${rc2}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist_evolve.orig" "${D}/inlist_evolve"
(cd "${D}" && ./re > out_s3_re2.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/make_planets_stage3_re2" LOGS/history.data LOGS/profiles.index planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod
record_extra_profiles "${D}" LOGS make_planets_stage3_re2 "${PROFILES_META}"

# 3. binary/jdot_gr_check
BIN_BUILD="${SCRATCH_DIR}/build_jdot_gr_check"
copy_case binary jdot_gr_check "${BIN_BUILD}"
build_case "${BIN_BUILD}"

# 3a. jdot_gr_check_re1 (single interrupt at 50)
D="${SCRATCH_DIR}/jdot_gr_check_re1"
copy_case binary jdot_gr_check "${D}"
cp "${BIN_BUILD}/binary" "${D}/binary"
cp "${D}/inlist1" "${D}/inlist1.orig"
set_max_model_number "${D}/inlist1" 50
rc="$(run_interrupt "${D}" out_step1.txt ./binary)"
test -f "${D}/photos/b_x050"
test -f "${D}/photos/1_x050"
prem=false; [ -e "${D}/final.mod" ] && prem=true
printf "jdot_gr_check_re1\t%s\t%s\n" "${rc}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist1.orig" "${D}/inlist1"
(cd "${D}" && ./re x050 > out_re1.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/jdot_gr_check_re1" binary_history.data LOGS1/history.data LOGS1/profiles.index final.mod
record_extra_profiles "${D}" LOGS1 jdot_gr_check_re1 "${PROFILES_META}"

# 3b. jdot_gr_check_re2 (double interrupt at 50 and 100)
D="${SCRATCH_DIR}/jdot_gr_check_re2"
copy_case binary jdot_gr_check "${D}"
cp "${BIN_BUILD}/binary" "${D}/binary"
cp "${D}/inlist1" "${D}/inlist1.orig"
set_max_model_number "${D}/inlist1" 50
rc1="$(run_interrupt "${D}" out_step1.txt ./binary)"
test -f "${D}/photos/b_x050"
test -f "${D}/photos/1_x050"
set_max_model_number "${D}/inlist1" 100
rc2="$(run_interrupt "${D}" out_step2.txt ./re x050)"
test -f "${D}/photos/b_x100"
test -f "${D}/photos/1_x100"
prem=false; [ -e "${D}/final.mod" ] && prem=true
printf "jdot_gr_check_re2\t%s,%s\t%s\n" "${rc1}" "${rc2}" "${prem}" >> "${STATUS_META}"
cp "${D}/inlist1.orig" "${D}/inlist1"
(cd "${D}" && ./re > out_re2.txt 2>&1)
copy_declared "${D}" "${OUT_DIR}/jdot_gr_check_re2" binary_history.data LOGS1/history.data LOGS1/profiles.index final.mod
record_extra_profiles "${D}" LOGS1 jdot_gr_check_re2 "${PROFILES_META}"

# Write provenance and SHA-256 manifest
MESA_VER="$(tr -d '[:space:]' < "${MESA_DIR}/data/version_number")"
COMPILER_VER="$(gfortran --version | head -n 1 | sed -E 's/^GNU Fortran \([^)]*\) ([0-9.]+).*/gfortran \1/')"
python3 - "$OUT_DIR" "$MESA_VER" "$COMPILER_VER" "$PROFILES_META" "$STATUS_META" <<'PY'
import hashlib, pathlib, sys

out_dir = pathlib.Path(sys.argv[1])
mesa_ver = sys.argv[2]
compiler_ver = sys.argv[3]
profiles_meta = pathlib.Path(sys.argv[4])
status_meta = pathlib.Path(sys.argv[5])

PROV_KEYS = frozenset({"compiler", "build", "MESA_SDK_version", "math_backend", "date"})

def masked_history_bytes(raw: bytes) -> bytes:
    lines = raw.splitlines(keepends=True)
    if len(lines) < 3:
        return raw
    hdr_cols = lines[1].decode("utf-8").split()
    hdr_vals = lines[2].decode("utf-8").split()
    if len(hdr_cols) != len(hdr_vals):
        return raw
    # Replace only the value token spans for provenance keys.
    text = lines[2].decode("utf-8")
    out = []
    pos = 0
    for col, val in zip(hdr_cols, hdr_vals):
        idx = text.find(val, pos)
        if idx < 0:
            return raw
        out.append(text[pos:idx])
        out.append("<PROVENANCE>" if col in PROV_KEYS else val)
        pos = idx + len(val)
    out.append(text[pos:])
    lines[2] = "".join(out).encode("utf-8")
    return b"".join(lines)

manifest = out_dir / "mesa_26_4_1_cli_restart_manifest.tsv"
header = [
    f"# mesa_version: {mesa_ver}",
    "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
    f"# compiler: {compiler_ver}",
    "# sdk_version: x86_64-linux-26.6.1",
    "# math_backend: CRMATH",
    "# omp_num_threads: 1",
    "# recipe: benchmarks/fortran_mesa/recipes/cli_restart_oracles.toml",
    "# status_notes: " + "; ".join(
        line.replace("\t", " ")
        for line in status_meta.read_text(encoding="utf-8").splitlines()[1:]
    ),
    "# scenario\trelpath\tcommitted\tsize_bytes\tsha256\tmasked_sha256",
]
rows = []
for p in sorted(out_dir.rglob("*")):
    if not p.is_file():
        continue
    rel_all = p.relative_to(out_dir).as_posix()
    if rel_all in ("run_cli_restart_oracles.sh", manifest.name):
        continue
    parts = rel_all.split("/", 1)
    scenario, rel = parts[0], parts[1]
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if p.name in ("history.data", "binary_history.data"):
        msha = hashlib.sha256(masked_history_bytes(raw)).hexdigest()
    else:
        msha = sha
    rows.append(f"{scenario}\t{rel}\tyes\t{len(raw)}\t{sha}\t{msha}")

if profiles_meta.exists():
    for line in profiles_meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        scen, rel, sz, sha = line.split("\t")
        rows.append(f"{scen}\t{rel}\tno\t{sz}\t{sha}\t{sha}")

manifest.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
print(f"wrote {manifest} ({len(rows)} entries)")
PY
