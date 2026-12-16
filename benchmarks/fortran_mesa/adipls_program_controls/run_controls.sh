#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs MESA 26.4.1's standalone ADIPLS program on six control decks derived
# from adipls/test (second_ok, second_eof, irotkr11, itr6, itr4, empty), as
# recorded in benchmarks/fortran_mesa/recipes/adipls_program_controls.toml
# (#1791). Needs MESA_DIR and SCRATCH_DIR (an empty directory); copies
# captured inputs and outputs into OUT_DIR (defaults to the caller's cwd).
set -euo pipefail

export aprgdir="${MESA_DIR}/adipls/adipack.c"
export PATH="${MESA_DIR}/adipls/adipack.c/bin:${PATH}"
out_root="$(cd "${OUT_DIR:-.}" 2>/dev/null && pwd || { mkdir -p "${OUT_DIR}" && cd "${OUT_DIR}" && pwd; })"
mkdir -p "${SCRATCH_DIR}"
cd "${SCRATCH_DIR}"

fgong-amdl.d "${MESA_DIR}/adipls/test/Gemma.fgong" amdl.mesa > /dev/null
get-input "${MESA_DIR}/adipls/test/adipls.c.in" > adipls.c.pruned.in
"${aprgdir}/adipls/adipls.c.d.x" < adipls.c.pruned.in > base_stdout.txt 2>/dev/null

run_case() {
  local name="$1"
  shift
  local dir="${SCRATCH_DIR}/${name}"
  local dest="${out_root}/${name}"
  mkdir -p "${dest}"
  (
    cd "${dir}"
    cp "${SCRATCH_DIR}/amdl.mesa" amdl.mesa
    "${aprgdir}/adipls/adipls.c.d.x" < deck.in > stdout.txt 2>/dev/null
  )
  for f in deck.in stdout.txt ttt.adipls.prt fort.9 agsm.mesa ttt.adipls.ssm adipls-status.log "$@"; do
    cp "${dir}/${f}" "${dest}/${f}"
  done
}

# 1. second_ok: second parameter set reusing loaded model with `osc` update.
mkdir -p "${SCRATCH_DIR}/second_ok"
{
  cat adipls.c.pruned.in
  printf '%s\n' "osc" "2,0,10,1,0,0,1,1" "1,100,1,1,10" "0,2,2,500" "0,-1,0,-1"
} > "${SCRATCH_DIR}/second_ok/deck.in"
run_case second_ok

# 2. second_eof: second cntrd selects sections but reaches EOF before reading mod.
mkdir -p "${SCRATCH_DIR}/second_eof"
{
  cat adipls.c.pruned.in
  printf '%s\n' "mod.osc.int.out"
} > "${SCRATCH_DIR}/second_eof/deck.in"
run_case second_eof

# 3. irotkr11: rotation kernel unit 12 + omega.dat + obsrot.out (l = 1).
mkdir -p "${SCRATCH_DIR}/irotkr11"
cat > "${SCRATCH_DIR}/irotkr11/omega.dat" <<'EOF'
# r/R omega
0.0 1.0d-6
0.5 1.5d-6
1.0 2.0d-6
EOF
awk '
  NR == 6 { print "12 '\''rotker.mesa'\''" }
  NR == 10 { print "1,0,0,1,,,,,,,"; next }
  NR == 21 { print "11,0,0,0,1"; next }
  { print }
  END { print "omega.dat"; print "obsrot.out" }
' adipls.c.pruned.in > "${SCRATCH_DIR}/irotkr11/deck.in"
run_case irotkr11 omega.dat obsrot.out rotker.mesa

# 4. itr6: formatted trial frequencies (`itrsig = 6`) from unit 10 obs.frq.
mkdir -p "${SCRATCH_DIR}/itr6"
cat > "${SCRATCH_DIR}/itr6/obs.frq" <<'EOF'
# comment
0 1 1800.0 / slash comment
2*1 2500.0
EOF
awk '
  NR == 6 { print "10 '\''obs.frq'\''" }
  NR == 11 { print "6, 220, 1, 1, 10"; next }
  NR == 12 { print "0, 1, 1, 0"; next }
  { print }
' adipls.c.pruned.in > "${SCRATCH_DIR}/itr6/deck.in"
run_case itr6 obs.frq

# 5. itr4: unformatted short-summary trial frequencies (`itrsig = 4`) on unit 10.
mkdir -p "${SCRATCH_DIR}/itr4"
cp "${SCRATCH_DIR}/ttt.adipls.ssm" "${SCRATCH_DIR}/itr4/trial.ssm"
awk '
  NR == 6 { print "10 '\''trial.ssm'\''" }
  NR == 11 { print "4, 220, 1, 1, 10"; next }
  NR == 12 { print "0, 1, 1, 0"; next }
  { print }
' adipls.c.pruned.in > "${SCRATCH_DIR}/itr4/deck.in"
run_case itr4

# 6. empty: blank next cntrd record exits with ierr_param = -1.
mkdir -p "${SCRATCH_DIR}/empty"
{
  cat adipls.c.pruned.in
  printf '\n'
} > "${SCRATCH_DIR}/empty/deck.in"
run_case empty
