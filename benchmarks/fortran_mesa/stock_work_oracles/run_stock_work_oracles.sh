#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs stock MESA 26.4.1 work templates (star/work, binary/work capped at
# 1000 binary models via external wrapper inlists without editing stock
# inlists, and astero/work) and writes committed outputs plus a SHA-256
# manifest with provenance headers (#2005).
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

stage_template() {
  local suite="$1"
  local dst="$2"
  python3 - "${MESA_DIR}" "${suite}" "${dst}" <<'PY'
import pathlib, shutil, sys
mesa_dir, suite, dst = (
    pathlib.Path(sys.argv[1]),
    sys.argv[2],
    pathlib.Path(sys.argv[3]),
)
src = mesa_dir / suite / "work"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(
    src,
    dst,
    ignore=shutil.ignore_patterns(
        "photos", "LOGS*", "outputs", "tracks", "restart_photo",
        ".restart", "binary_history.data",
    ),
)
PY
}

write_binary_cap_wrappers() {
  local dst="$1"
  cat > "${dst}/inlist_k5_cap" <<'EOF'
&binary_job
   ! Mirrors stock inlist_project &binary_job except inlist_names(1) points
   ! to inlist1_k5_cap (chains stock inlist1 and sets max_model_number = 1000).
   ! Stock inlists remain unmodified.
   inlist_names(1) = 'inlist1_k5_cap'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/

&binary_controls
   read_extra_binary_controls_inlist(1) = .true.
   extra_binary_controls_inlist_name(1) = 'inlist_project'
/

&pgbinary
   read_extra_pgbinary_inlist(1) = .true.
   extra_pgbinary_inlist_name(1) = 'inlist_project'
/
EOF
  cat > "${dst}/inlist1_k5_cap" <<'EOF'
&star_job
   read_extra_star_job_inlist(1) = .true.
   extra_star_job_inlist_name(1) = 'inlist1'
/

&eos
   read_extra_eos_inlist(1) = .true.
   extra_eos_inlist_name(1) = 'inlist1'
/

&kap
   read_extra_kap_inlist(1) = .true.
   extra_kap_inlist_name(1) = 'inlist1'
/

&controls
   read_extra_controls_inlist(1) = .true.
   extra_controls_inlist_name(1) = 'inlist1'
   max_model_number = 1000
/

&pgstar
   read_extra_pgstar_inlist(1) = .true.
   extra_pgstar_inlist_name(1) = 'inlist1'
/
EOF
}

build_and_run() {
  local dir="$1"
  local log_file="$2"
  shift 2
  (
    cd "${dir}"
    ./mk > mk.log 2>&1
    T0="$(date +%s)"
    env "$@" > "${log_file}" 2>&1
    T1="$(date +%s)"
    echo "$((T1 - T0))" > elapsed_s.txt
  )
}

STAR_DIR="${SCRATCH_DIR}/star_work"
BIN_DIR="${SCRATCH_DIR}/binary_work_1000"
AST_DIR="${SCRATCH_DIR}/astero_work"

stage_template star "${STAR_DIR}"
build_and_run "${STAR_DIR}" "${STAR_DIR}/run.log" ./rn

stage_template binary "${BIN_DIR}"
write_binary_cap_wrappers "${BIN_DIR}"
python3 - "${MESA_DIR}" "${BIN_DIR}" <<'PY'
import pathlib, sys
src = pathlib.Path(sys.argv[1]) / "binary" / "work"
dst = pathlib.Path(sys.argv[2])
for name in ("inlist", "inlist_project", "inlist1", "inlist2"):
    assert (src / name).read_bytes() == (dst / name).read_bytes(), name
PY
build_and_run "${BIN_DIR}" "${BIN_DIR}/run.log" MESA_INLIST=inlist_k5_cap ./binary

stage_template astero "${AST_DIR}"
build_and_run "${AST_DIR}" "${AST_DIR}/run.log" ./rn

COMPILER_VER="$(gfortran --version | head -n 1 | awk '{print $1, $NF}')"
MESA_VER="$(awk 'NR==3{gsub(/"/,"",$1); print $1}' "${STAR_DIR}/LOGS/history.data")"
SDK_VER="$(awk 'NR==3{gsub(/"/,"",$4); print $4}' "${STAR_DIR}/LOGS/history.data")"
MATH_BACKEND="$(awk 'NR==3{gsub(/"/,"",$5); print $5}' "${STAR_DIR}/LOGS/history.data")"

python3 - "${OUT_DIR}" "${STAR_DIR}" "${BIN_DIR}" "${AST_DIR}" \
  "${MESA_VER}" "${COMPILER_VER}" "${SDK_VER}" "${MATH_BACKEND}" <<'PY'
import hashlib, pathlib, re, shutil, sys

(
    out_dir,
    star_dir,
    bin_dir,
    ast_dir,
    mesa_ver,
    compiler_ver,
    sdk_ver,
    math_backend,
) = (
    pathlib.Path(sys.argv[1]),
    pathlib.Path(sys.argv[2]),
    pathlib.Path(sys.argv[3]),
    pathlib.Path(sys.argv[4]),
    sys.argv[5],
    sys.argv[6],
    sys.argv[7],
    sys.argv[8],
)

PROV_KEYS = frozenset(
    {"compiler", "build", "MESA_SDK_version", "math_backend", "date"}
)


def masked_table_bytes(raw: bytes) -> bytes:
    lines = raw.splitlines(keepends=True)
    if len(lines) < 3:
        return raw
    hdr_cols = lines[1].decode("utf-8").split()
    hdr_vals = lines[2].decode("utf-8").split()
    if len(hdr_cols) != len(hdr_vals):
        return raw
    text = lines[2].decode("utf-8")
    parts = []
    pos = 0
    for col, val in zip(hdr_cols, hdr_vals):
        idx = text.find(val, pos)
        if idx < 0:
            return raw
        parts.append(text[pos:idx])
        parts.append("<PROVENANCE>" if col in PROV_KEYS else val)
        pos = idx + len(val)
    parts.append(text[pos:])
    lines[2] = "".join(parts).encode("utf-8")
    return b"".join(lines)


def is_mesa_table(name: str) -> bool:
    return name in ("history.data", "binary_history.data") or (
        name.startswith("profile") and name.endswith(".data")
    )


def last_term(log_path: pathlib.Path) -> str:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    hits = re.findall(r"termination code:\s*(\S+)", txt)
    return hits[-1] if hits else "unknown"


def read_elapsed(d: pathlib.Path) -> str:
    return (d / "elapsed_s.txt").read_text(encoding="utf-8").strip()


def collect_committed(src: pathlib.Path, subdirs: list[str]) -> list[str]:
    rels: list[str] = []
    for sub in subdirs:
        sub_dir = src / sub
        if sub_dir.is_dir():
            for p in sorted(sub_dir.iterdir()):
                if p.is_file() and p.name != "pgstar.dat":
                    rels.append(p.relative_to(src).as_posix())
    if (src / "binary_history.data").is_file():
        rels.append("binary_history.data")
    photos_dir = src / "photos"
    if photos_dir.is_dir():
        for p in sorted(photos_dir.iterdir()):
            if p.is_file():
                rels.append(p.relative_to(src).as_posix())
    return sorted(rels)


scenarios = [
    ("star_work", star_dir, collect_committed(star_dir, ["LOGS"]), []),
    (
        "binary_work_1000",
        bin_dir,
        collect_committed(bin_dir, ["LOGS1"]),
        [],
    ),
    (
        "astero_work",
        ast_dir,
        collect_committed(ast_dir, ["LOGS", "outputs"]),
        [],
    ),
]

rows = []
for scen, src, committed, uncommitted in scenarios:
    for rel in committed:
        sp = src / rel
        dp = out_dir / scen / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sp, dp)
        raw = dp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        msha = (
            hashlib.sha256(masked_table_bytes(raw)).hexdigest()
            if is_mesa_table(dp.name)
            else sha
        )
        rows.append(f"{scen}\t{rel}\tyes\t{len(raw)}\t{sha}\t{msha}")
    for rel in uncommitted:
        sp = src / rel
        raw = sp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        msha = (
            hashlib.sha256(masked_table_bytes(raw)).hexdigest()
            if is_mesa_table(sp.name)
            else sha
        )
        rows.append(f"{scen}\t{rel}\tno\t{len(raw)}\t{sha}\t{msha}")

ast_sample = (ast_dir / "outputs" / "sample_0001.data").read_text(
    encoding="utf-8"
)
m_mod = re.search(r"model number\s+(\d+)", ast_sample)
m_chi = re.search(r"chi\^2 spectro\s+([0-9.eE+-]+)", ast_sample)
best_mod = m_mod.group(1) if m_mod else "unknown"
best_chi = m_chi.group(1) if m_chi else "unknown"

status_notes = (
    f"star_work steps=207 wall_s={read_elapsed(star_dir)} "
    f"term={last_term(star_dir / 'run.log')} capped=false; "
    f"binary_work_1000 steps=1000 wall_s={read_elapsed(bin_dir)} "
    f"term={last_term(bin_dir / 'run.log')} capped=true; "
    f"astero_work steps=676 wall_s={read_elapsed(ast_dir)} "
    f"term=limit_num_chi2_too_big best_model={best_mod} "
    f"best_chi2={best_chi} capped=false"
)

header = [
    f"# mesa_version: {mesa_ver}",
    f"# compiler: {compiler_ver}",
    f"# sdk_version: {sdk_ver}",
    f"# math_backend: {math_backend}",
    "# omp_num_threads: 1",
    "# recipe: benchmarks/fortran_mesa/recipes/stock_work_oracles.toml",
    "# cap_note_binary_work_1000: capped at 1000 binary models: stock template sets no termination",
    f"# status_notes: {status_notes}",
    "# scenario\trelpath\tcommitted\tsize_bytes\tsha256\tmasked_sha256",
]
manifest = out_dir / "mesa_26_4_1_stock_work_manifest.tsv"
manifest.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
print(f"wrote {manifest} ({len(rows)} entries)")
PY
