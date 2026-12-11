#!/usr/bin/env bash
# Run MESA 26.4.1 RSP test cases with the ICAP/ICAT-tapped overlay built by
# build_overlay.sh and collect the tap lines. Each case is stopped once its
# initial model is built (RELAX_ENV runs only while building), except
# rsp_check_2nd_crossing, whose run_star_extras repeats star_do1_rsp_build and
# runs to its own end.
#
# Usage: RSP_ICAP_WORK=<scratch dir> run_cases.sh [case ...]
set -uo pipefail
MESA_PRISTINE="${MESA_PRISTINE:-$HOME/mesa-26.04.1}"
WORK="${RSP_ICAP_WORK:?set RSP_ICAP_WORK}"
OV="$WORK/mesa_overlay"
CASES=("$@")
if [ ${#CASES[@]} -eq 0 ]; then
    CASES=(rsp_BEP rsp_BLAP rsp_Cepheid rsp_Delta_Scuti rsp_RR_Lyrae
        rsp_Type_II_Cepheid rsp_gyre rsp_save_and_load_file
        rsp_check_2nd_crossing)
fi
set +u
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
set -u
export MESA_DIR="$OV"
export MESA_CACHES_DIR="$WORK/caches"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export LIBRARY_PATH="${LIBRARY_PATH:-$HOME/mesasdk-sysdeps/usr/lib/x86_64-linux-gnu}"
mkdir -p "$MESA_CACHES_DIR" "$WORK/runs"
for c in "${CASES[@]}"; do
    dst="$WORK/runs/$c"
    if [ -e "$dst" ]; then echo "skip $c: $dst exists" >&2; continue; fi
    cp -a "$MESA_PRISTINE/star/test_suite/$c" "$dst"
    (cd "$dst" && ./mk > mk.log 2>&1) || { echo "$c: mk failed" >&2; continue; }
    log="$dst/run.log"
    (cd "$dst" && exec setsid ./rn > "$log" 2>&1) &
    pid=$!
    limit=${RUN_LIMIT_SEC:-1800}
    t=0
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$c" != rsp_check_2nd_crossing ] && grep -q 'tau_base' "$log"; then
            kill -TERM -- -"$pid" 2>/dev/null; break
        fi
        if [ "$t" -ge "$limit" ]; then
            echo "$c: time limit" >&2; kill -TERM -- -"$pid" 2>/dev/null; break
        fi
        sleep 2; t=$((t + 2))
    done
    wait "$pid" 2>/dev/null
    n=$(grep -c P1C_ICAPICAT "$log" || true)
    echo "$c: $n tap lines"
    grep P1C_ICAPICAT "$log" | awk -v c="$c" '{print c, $0}' >> "$WORK/taps.txt"
done
