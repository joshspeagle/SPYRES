#!/usr/bin/env bash
# Run one ADIPLS-calling MESA 26.4.1 astero case from the pristine build, with
# no LOAD_EXTRAS objects, and keep the ADIPLS unit files (#171).
#
# Usage:
#   OUT=<scratch dir> run_case.sh <case> [tap]
#
# With `tap`, the run is made with ssm_write_tap.so preloaded (build it with
# `gcc -O2 -shared -fPIC ssm_write_tap.c -o ssm_write_tap.so -ldl`), which
# appends every array sigout writes to <case dir>/ssm_tap.txt.
set -euo pipefail
CASE="${1:?usage: run_case.sh <case> [tap]}"
MODE="${2:-plain}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/scripts/mesa_reference/env_mesa.sh"
: "${OUT:?set OUT to a scratch directory}"
export MESA_SKIP_OPTIONAL=t
mkdir -p "$OUT"
dest="$OUT/$CASE"
[ -e "$dest" ] && { echo "refusing to overwrite $dest" >&2; exit 1; }
cp -r "$MESA_DIR/astero/test_suite/$CASE" "$dest"
cd "$dest"
make -C make MESA_DIR="$MESA_DIR" > mk.log 2>&1
start=$(date +%s)
if [ "$MODE" = tap ]; then
    SSM_TAP_FILE="$dest/ssm_tap.txt" LD_PRELOAD="${SSM_TAP_SO:-$HERE/ssm_write_tap.so}" \
        ./rn > out.txt 2>&1 || echo "rn exit $?" >> out.txt
else
    ./rn > out.txt 2>&1 || echo "rn exit $?" >> out.txt
fi
echo "wall_s=$(( $(date +%s) - start ))" >> out.txt
tail -n 3 out.txt
