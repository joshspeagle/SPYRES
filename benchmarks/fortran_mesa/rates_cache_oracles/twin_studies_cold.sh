#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# MESA 26.4.1 star/twin_studies from an empty rate-table cache (#1656).
#
# Both stars of the case run in one process. With an empty cache the first
# star creates its rate tables, which fills the lazily set rates caches; the
# second star's net is then ordered differently and its `approx21` positions
# overwrite the first star's, so star 1's history departs from the warm-cache
# reference run. Both stars write the shared LOGS/history.data, as in the
# reference run; this recipe keeps that file and the run's terminal output.
#
# Usage (with MESA_DIR and MESASDK_ROOT as for run_mesa_case_26_4_1.sh):
#   WORK=<scratch dir> twin_studies_cold.sh
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$HERE/../../../scripts/mesa_reference/run_mesa_case_26_4_1.sh"
: "${WORK:?set WORK to an empty scratch directory}"
mkdir -p "$WORK/caches"
if [ -n "$(ls -A "$WORK/caches")" ]; then
    echo "refusing to run: $WORK/caches is not empty" >&2
    exit 1
fi
# An empty MESA_CACHES_DIR: no rates_cache entries exist when the run starts.
MESA_CACHES_DIR="$WORK/caches" OUT="$WORK/runs" bash "$RUNNER" star twin_studies
dest="$HERE/twin_studies_cold"
mkdir -p "$dest"
cp "$WORK/runs/twin_studies/LOGS/history.data" "$dest/history.data"
grep -c "create rate data for" "$WORK/runs/twin_studies/out.txt" > "$dest/created_tables.txt" || true
echo "wrote $dest"
