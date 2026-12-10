#!/usr/bin/env bash
# Run star test-suite cases with the tapped overlay (build_overlay.sh) and
# collect each case's sticky_tap.txt. Upstream inlists are unmodified.
#
# Usage: STICKY_TAP_WORK=<scratch dir> run_cases.sh <case>...
# Environment: MESASDK_ROOT; MESA_CACHES_DIR (scratch, holding *_cache dirs);
#              OMP_NUM_THREADS (default 4, as the reference runs).
# Output: <work>/runs/<case>/ (run directory, sticky_tap.txt, out.txt) and a
#         summary line per case in <work>/summary.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
WORK="${STICKY_TAP_WORK:?set STICKY_TAP_WORK}"
: "${MESA_CACHES_DIR:?set MESA_CACHES_DIR to a scratch cache directory}"
export MESA_DIR="$WORK/mesa"
export OUT="$WORK/runs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for c in "$@"; do
    bash "$REPO/scripts/mesa_reference/run_mesa_case_26_4_1.sh" star "$c" skip > "$WORK/$c.run.log" 2>&1
    tap="$OUT/$c/sticky_tap.txt"
    if [ -f "$tap" ]; then
        summary=$(awk '$1=="CALL"{n++; u+=$6; t+=$7; g+=$8} END{printf "calls=%d unset_reads=%d true_reads=%d true_reads_iter_gt3=%d", n, u, t, g}' "$tap")
    else
        summary="no tap file"
    fi
    echo "$c $summary $(grep -c 'rn exit' "$OUT/$c/out.txt" 2>/dev/null | sed 's/^/rn_exit_lines=/') $(grep 'wall_s=' "$OUT/$c/out.txt" 2>/dev/null)" >> "$WORK/summary.txt"
done
