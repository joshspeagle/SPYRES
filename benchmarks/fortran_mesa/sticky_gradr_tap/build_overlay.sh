#!/usr/bin/env bash
# Build a MESA 26.4.1 overlay whose libstar carries the sticky-gradr tap
# (mesa_sticky_tap.patch). The pristine MESA tree is only read.
#
# Usage: STICKY_TAP_WORK=<scratch dir> build_overlay.sh
# Environment:
#   MESA_PRISTINE     built MESA 26.4.1 tree (default: $HOME/mesa-26.04.1)
#   MESASDK_ROOT      MESA SDK x86_64-linux-26.6.1
#   STICKY_TAP_WORK   scratch directory; <work>/mesa must not exist yet
# Output: <work>/mesa, a MESA_DIR whose star/ is rebuilt with the tap.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRISTINE="${MESA_PRISTINE:-$HOME/mesa-26.04.1}"
WORK="${STICKY_TAP_WORK:?set STICKY_TAP_WORK to a scratch directory}"
DEST="$WORK/mesa"
[ -e "$DEST" ] && { echo "refusing: $DEST exists" >&2; exit 2; }
mkdir -p "$DEST"
# Real copies of star/, lib/ and include/; symlinks for everything else
# (the overlay recipe: star's export installs into the overlay's own lib/).
for entry in "$PRISTINE"/* "$PRISTINE"/.[!.]*; do
    [ -e "$entry" ] || continue
    name="$(basename "$entry")"
    case "$name" in
        star|lib|include) cp -a "$entry" "$DEST/$name" ;;
        *) ln -s "$entry" "$DEST/$name" ;;
    esac
done
patch -d "$DEST" -p1 < "$HERE/mesa_sticky_tap.patch"
set +u
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
set -u
export LIBRARY_PATH="${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export MESA_DIR="$DEST"
(cd "$DEST/star" && ./mk > "$WORK/star_mk.log" 2>&1 && ./export >> "$WORK/star_mk.log" 2>&1)
n_overlay=$(strings "$DEST/lib/libstar.a" | grep -c 'sticky_tap.txt' || true)
n_pristine=$(strings "$PRISTINE/lib/libstar.a" | grep -c 'sticky_tap.txt' || true)
echo "tap marker: overlay=$n_overlay pristine=$n_pristine"
[ "$n_overlay" -gt 0 ] && [ "$n_pristine" -eq 0 ]
