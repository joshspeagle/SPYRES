#!/usr/bin/env bash
# Run one upstream MESA 26.4.1 test_suite case with a real MESA build.
#
# Adapted directly from SPYRES notes/audit/tools/run_mesa_case.sh for MESA
# release 26.4.1 (which uses make/makefile via `make -C make` rather than a
# top-level Makefile). Zero inlists or upstream files are modified. For cases
# that invoke GYRE or ADIPLS, links the external `pulse_tap` object via
# `LOAD_EXTRAS1` so every returned mode (frequency, inertia, growth rate) and
# the exact model it was computed from are recorded under `pulse_tap/`.
#
# Usage:
#   OUT=<work dir> run_mesa_case_26_4_1.sh <star|binary|astero> <case> [full]

set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MESA_RELEASE="${MESA_RELEASE:-26.4.1}"
ROOT_DIR="${MESA_GROUND_TRUTH_ROOT:-$HOME/mesa-ground-truth-${MESA_RELEASE}}"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_mesa.sh"

: "${MESA_DIR:?set MESA_DIR to a built MESA checkout}"
: "${MESASDK_ROOT:?set MESASDK_ROOT to the MESA SDK}"
: "${OUT:?set OUT to a scratch directory for case copies}"

mod=$1
case_name=$2
mode=${3:-skip}

mkdir -p "$OUT"
dest="$OUT/$case_name"
if [ -e "$dest" ]; then
    echo "refusing to overwrite existing $dest" >&2
    exit 1
fi

cp -r "$MESA_DIR/$mod/test_suite/$case_name" "$dest"
cd "$dest"

LOAD_EXTRAS1_VAL=""
if [ "$mod" = "astero" ]; then
    LOAD_EXTRAS1_VAL="$ROOT_DIR/build/pulse_tap_gyre.o $ROOT_DIR/build/pulse_tap_adipls.o $ROOT_DIR/build/pulse_tap_wrap_all.o -Wl,--wrap=__gyre_mesa_m_MOD_set_model -Wl,--wrap=__gyre_mesa_m_MOD_get_modes -Wl,--wrap=adipls_ -Wl,--wrap=spcout_adi_"
elif [[ "$case_name" == gyre_in_mesa_* ]] || [ "$case_name" = "rsp_gyre" ]; then
    LOAD_EXTRAS1_VAL="$ROOT_DIR/build/pulse_tap_gyre.o $ROOT_DIR/build/pulse_tap_wrap_gyre.o -Wl,--wrap=__gyre_mesa_m_MOD_set_model -Wl,--wrap=__gyre_mesa_m_MOD_get_modes"
fi

# Optional per-track history tap for astero search cases (#430): set
# HISTORY_TAP_OBJ to the compiled
# benchmarks/fortran_mesa/astero_track_tap/history_tap_wrap.c object. It copies
# LOGS/history.data to history_tap/track_NNNN.data after every run1_star call.
if [ -n "${HISTORY_TAP_OBJ:-}" ]; then
    LOAD_EXTRAS1_VAL="$LOAD_EXTRAS1_VAL $HISTORY_TAP_OBJ -Wl,--wrap=__run_star_support_MOD_run1_star"
fi

# Optional pulse-export state tap (#491): set PULSE_TAP_OBJS to the compiled
# benchmarks/fortran_mesa/pulse_export_tap/ objects. It dumps the star state
# before every export_pulse_data call and copies the file MESA wrote.
if [ -n "${PULSE_TAP_OBJS:-}" ]; then
    LOAD_EXTRAS1_VAL="$LOAD_EXTRAS1_VAL $PULSE_TAP_OBJS -Wl,--wrap=__pulse_MOD_export_pulse_data"
fi

# Optional LAPACK DGEEV tap (#807): set DGEEV_TAP_OBJ to the compiled
# benchmarks/fortran_mesa/lina_dgeev_oracle/dgeev_tap_wrap.c object. It records
# the arguments and outputs of each DGEEV call (RSP's LINA) in dgeev_tap/.
if [ -n "${DGEEV_TAP_OBJ:-}" ]; then
    LOAD_EXTRAS1_VAL="$LOAD_EXTRAS1_VAL $DGEEV_TAP_OBJ -Wl,--wrap=dgeev_"
fi

# Optional per-stage LOGS tap (P2-B full reference bundle): when
# CAPTURE_STAGE_LOGS=1, snapshots LOGS after each `do_one` stage into
# `stage_logs/part_NN_<inlist>/` without modifying `$MESA_DIR` or inlists.
CAPTURE_STAGE_LOGS="${CAPTURE_STAGE_LOGS:-0}"

if [ -f Makefile ] || [ -f makefile ]; then
    if [ -n "$LOAD_EXTRAS1_VAL" ]; then
        make MESA_DIR="$MESA_DIR" WITH_PGSTAR=no LOAD_EXTRAS1="$LOAD_EXTRAS1_VAL" > mk.log 2>&1
    else
        make MESA_DIR="$MESA_DIR" WITH_PGSTAR=no > mk.log 2>&1
    fi
else
    if [ -n "$LOAD_EXTRAS1_VAL" ]; then
        make -C make MESA_DIR="$MESA_DIR" LOAD_EXTRAS1="$LOAD_EXTRAS1_VAL" > mk.log 2>&1
    else
        make -C make MESA_DIR="$MESA_DIR" > mk.log 2>&1
    fi
fi

if [ "$mode" = "full" ]; then
    unset MESA_SKIP_OPTIONAL || true
else
    export MESA_SKIP_OPTIONAL=t
fi

start=$(date +%s)
if [ "$CAPTURE_STAGE_LOGS" = "1" ]; then
    STAGE_HELPER="$SCRIPT_DIR/stage_logs_helper.sh"
    python3 -c '
import pathlib, sys
helper = sys.argv[1]
rn = pathlib.Path("rn").read_text(encoding="utf-8")
out_lines = []
hooked = False
for line in rn.splitlines(keepends=True):
    out_lines.append(line)
    if "test_suite_helpers" in line and line.lstrip().startswith(("source ", ". ")):
        out_lines.append(f"source \"{helper}\"\n")
        hooked = True
if not hooked:
    raise SystemExit("CAPTURE_STAGE_LOGS=1: rn does not source test_suite_helpers")
pathlib.Path(".rn_stage_capture").write_text("".join(out_lines), encoding="utf-8")
' "$STAGE_HELPER"
    chmod +x .rn_stage_capture
    bash ./.rn_stage_capture > out.txt 2>&1 || echo "rn exit $?" >> out.txt
else
    ./rn > out.txt 2>&1 || echo "rn exit $?" >> out.txt
fi
echo "wall_s=$(( $(date +%s) - start ))" >> out.txt
tail -n 25 out.txt
