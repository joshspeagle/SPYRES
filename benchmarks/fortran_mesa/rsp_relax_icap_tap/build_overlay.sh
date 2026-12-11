#!/usr/bin/env bash
# Build a MESA 26.4.1 overlay whose libstar.a prints ICAP/ICAT before the four
# uninitialised-integer tests of RELAX_ENV (rsp_relax_env.f90:369,384,401,416).
# The pristine tree is only read.
#
# Usage: RSP_ICAP_WORK=<scratch dir> build_overlay.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MESA_DIR="${MESA_DIR:-$HOME/mesa-26.04.1}"
WORK="${RSP_ICAP_WORK:?set RSP_ICAP_WORK to a scratch directory}"
OV="$WORK/mesa_overlay"
if [ -e "$OV" ]; then echo "refusing: $OV exists" >&2; exit 2; fi
set +u
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
set -u
mkdir -p "$OV"
for entry in "$MESA_DIR"/* "$MESA_DIR"/.[!.]*; do
    [ -e "$entry" ] || continue
    name="$(basename "$entry")"
    case "$name" in
        star|lib|include) cp -a "$entry" "$OV/$name" ;;
        *) ln -s "$entry" "$OV/$name" ;;
    esac
done
python3 "$HERE/apply_tap.py" "$OV/star/private/rsp_relax_env.f90"
(cd "$OV/star" && MESA_DIR="$OV" ./mk && MESA_DIR="$OV" ./export)
if [ "$(strings "$MESA_DIR/lib/libstar.a" | grep -c P1C_ICAPICAT || true)" != 0 ]; then
    echo "pristine libstar.a contains the tap; stop" >&2; exit 1
fi
if [ "$(strings "$OV/lib/libstar.a" | grep -c P1C_ICAPICAT || true)" = 0 ]; then
    echo "overlay libstar.a lacks the tap" >&2; exit 1
fi
echo "built $OV"
