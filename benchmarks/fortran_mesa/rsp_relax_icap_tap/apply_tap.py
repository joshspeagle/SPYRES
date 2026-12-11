#!/usr/bin/env python3
"""Insert ICAP/ICAT taps before the four `ICAx==NDIVAx+1` tests of RELAX_ENV.

Usage: apply_tap.py <overlay>/star/private/rsp_relax_env.f90

Each tap prints `P1C_ICAPICAT <upstream line> <ICAP> <ICAT> <NDIVAP> <NDIVAT>
<abs(DDT/dmN)<PREC1>` immediately before the upstream statement at
`star/private/rsp_relax_env.f90:369,384,401,416` (MESA 26.4.1).
"""
import hashlib
import sys

EXPECTED_SHA256 = (
    "26c1d51add3b47f3f464578f8e5195e796b580d4d4b9cf9bffb72cafbf1fdb6a"
)
LINES = (369, 384, 401, 416)

path = sys.argv[1]
raw = open(path, "rb").read()
if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
    sys.exit(f"{path}: not the MESA 26.4.1 rsp_relax_env.f90")
src = raw.decode().splitlines(keepends=True)
for ln in sorted(LINES, reverse=True):
    stmt = src[ln - 1]
    if "==NDIVA" not in stmt:
        sys.exit(f"line {ln} is not an ICAx==NDIVAx+1 test: {stmt!r}")
    indent = stmt[: len(stmt) - len(stmt.lstrip())]
    tap = (
        f"{indent}write(*,'(a,i5,4i12,l3)') 'P1C_ICAPICAT', {ln}, "
        "ICAP, ICAT, NDIVAP, NDIVAT, abs(DDT/dmN)<PREC1\n"
    )
    src.insert(ln - 1, tap)
open(path, "w").write("".join(src))
print(f"tapped {path} at lines {LINES}")
