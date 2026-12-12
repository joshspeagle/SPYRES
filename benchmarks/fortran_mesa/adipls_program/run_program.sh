#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs MESA 26.4.1's standalone ADIPLS program on its own test model
# (adipls/test/mkx), as recorded in
# benchmarks/fortran_mesa/recipes/adipls_program.toml (#171).
# Needs MESA_DIR (the MESA 26.4.1 tree) and SCRATCH_DIR (an empty
# directory); writes the outputs into SCRATCH_DIR.
set -euo pipefail
export aprgdir="${MESA_DIR}/adipls/adipack.c"
export PATH="${MESA_DIR}/adipls/adipack.c/bin:${PATH}"
cd "${SCRATCH_DIR}"
fgong-amdl.d "${MESA_DIR}/adipls/test/Gemma.fgong" amdl.mesa > /dev/null
get-input "${MESA_DIR}/adipls/test/adipls.c.in" > adipls.c.pruned.in
"${aprgdir}/adipls/adipls.c.d.x" < adipls.c.pruned.in > stdout.txt
