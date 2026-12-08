#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runner-side steps of the mesa-overlay workflow (.github/workflows/mesa-overlay.yml).
#
# Usage:
#   mesa_overlay_runner.sh prepare <min free GiB>
#   mesa_overlay_runner.sh pack <destination directory>
#   mesa_overlay_runner.sh unpack <directory holding the downloaded parts>
#
# All three work under $MESA_CI_ROOT, which holds the SDK (mesasdk/), the
# pristine MESA 26.4.1 tree (mesa-26.04.1/) and the gcov overlay
# (gcov-overlay/).
#
# The packed build leaves out the cache directories and the two large EOS
# table directories, data/eosFreeEOS_data (6.6 GB) and data/eosDT_data
# (2.5 GB), which MESA's ./install unpacks from eos/*.tar.xz and
# eos/helm_table.dat.xz; `unpack` runs MESA's own scripts for those two
# directories again and checks every file against the SHA-256 sums `pack`
# recorded, so a job never runs on tables that differ from the build's.
set -euo pipefail

ROOT="${MESA_CI_ROOT:?set MESA_CI_ROOT}"
MESA_NAME="mesa-26.04.1"
EOS_SUMS="mesa-build-eos-tables.sha256"
PART_PREFIX="mesa-build.tar.zst.part-"
PART_SUMS="mesa-build.parts.sha256"
# GitHub release assets are limited to 2 GiB per file; parts this size can
# also be attached to a release unchanged.
PART_SIZE="${MESA_CI_PART_SIZE:-1900m}"

eos_table_files() {
    # Regular files of the two regenerated EOS table directories, caches
    # excluded, NUL-separated and sorted, relative to the MESA tree.
    (cd "$ROOT/$MESA_NAME" &&
        find data/eosFreeEOS_data data/eosDT_data -path '*/cache' -prune \
            -o -type f -print0 | sort -z)
}

cmd_prepare() {
    local min_gib="${1:?minimum free GiB}"
    sudo apt-get update -q
    sudo apt-get install -y -q --no-install-recommends \
        tcsh zlib1g-dev libx11-dev zstd unzip xz-utils jq
    sudo mkdir -p "$ROOT"
    sudo chown "$(id -u):$(id -g)" "$ROOT"
    df -h / "$ROOT"
    local avail
    avail=$(df --output=avail -B1 "$ROOT" | tail -n 1 | tr -d ' ')
    if [ "$avail" -lt $((min_gib * 1024 * 1024 * 1024)) ]; then
        echo "::error::$ROOT has $((avail / 1024 ** 3)) GiB free, need $min_gib GiB"
        exit 1
    fi
}

cmd_pack() {
    local dest="${1:?destination directory}"
    mkdir -p "$dest"
    test -f "$ROOT/gcov-overlay/.spyres_gcov_overlay"
    test -f "$ROOT/gcov-overlay/gcov_build_summary.json"
    eos_table_files | (cd "$ROOT/$MESA_NAME" && xargs -0 sha256sum) \
        > "$ROOT/$EOS_SUMS"
    echo "EOS table files recorded: $(wc -l < "$ROOT/$EOS_SUMS")"
    python3 - "$ROOT" "$dest/mesa-build-info.json" <<'PY'
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
info = {
    "mesa": "MESA 26.4.1 (Zenodo record 19722306)",
    "mesa_zip_sha256": os.environ["MESA_ZIP_SHA256"],
    "mesasdk": "x86_64-linux-26.6.1 (Zenodo record 20598423)",
    "mesasdk_sha256": os.environ["MESASDK_SHA256"],
    "root": str(root),
    "repository": os.environ.get("GITHUB_REPOSITORY", ""),
    "commit": os.environ.get("GITHUB_SHA", ""),
    "run_id": os.environ.get("GITHUB_RUN_ID", ""),
    "gcov_build_summary": json.loads(
        (root / "gcov-overlay" / "gcov_build_summary.json").read_text()
    ),
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(info, indent=1) + "\n")
PY
    cp "$dest/mesa-build-info.json" "$ROOT/mesa-build-info.json"
    local start
    start=$(date +%s)
    tar -C "$ROOT" \
        --exclude="$MESA_NAME/data/*/cache/*" \
        --exclude="$MESA_NAME/data/eosFreeEOS_data" \
        --exclude="$MESA_NAME/data/eosDT_data" \
        -cf - mesasdk "$MESA_NAME" gcov-overlay "$EOS_SUMS" mesa-build-info.json |
        zstd -T0 -10 -q |
        split -b "$PART_SIZE" -d -a 2 - "$dest/$PART_PREFIX"
    (cd "$dest" && sha256sum "$PART_PREFIX"* > "$PART_SUMS")
    echo "pack_s=$(($(date +%s) - start))"
    ls -l "$dest"
    du -sh "$dest"
}

cmd_unpack() {
    local src="${1:?directory holding the parts}"
    local start
    start=$(date +%s)
    (cd "$src" && sha256sum -c "$PART_SUMS")
    cat "$src/$PART_PREFIX"* | zstd -dc -q | tar -x -C "$ROOT"
    rm -f "$src/$PART_PREFIX"*
    echo "extract_s=$(($(date +%s) - start))"
    # MESA's own unpacking of the tables left out of the pack
    # (eos/build_data_and_export runs these two among others).
    (cd "$ROOT/$MESA_NAME/eos" &&
        ./build_FreeEOS_data_and_export &&
        ./build_DT_data_and_export)
    (cd "$ROOT/$MESA_NAME" && sha256sum -c --quiet "$ROOT/$EOS_SUMS")
    local n_now n_rec
    n_now=$(eos_table_files | tr -cd '\0' | wc -c)
    n_rec=$(wc -l < "$ROOT/$EOS_SUMS")
    if [ "$n_now" -ne "$n_rec" ]; then
        echo "::error::EOS table directories hold $n_now files, the build had $n_rec"
        exit 1
    fi
    test -f "$ROOT/gcov-overlay/.spyres_gcov_overlay"
    echo "unpack_s=$(($(date +%s) - start))"
    df -h "$ROOT"
}

case "${1:-}" in
    prepare) shift; cmd_prepare "$@" ;;
    pack) shift; cmd_pack "$@" ;;
    unpack) shift; cmd_unpack "$@" ;;
    *)
        echo "usage: $0 prepare <GiB> | pack <dir> | unpack <dir>" >&2
        exit 64
        ;;
esac
