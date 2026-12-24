# SPDX-License-Identifier: GPL-3.0-or-later
"""A synthetic ``samply`` profile with exactly known bucket totals (``#2215``).

:func:`profile` builds a processed profile (the format ``samply record
--save-only`` writes) with a profiler thread, a driver thread and a worker
thread; :func:`symbols` is its symbol sidecar; :data:`MAP_TOML` is a small
bucket map. Folding the profile with that map gives :data:`EXPECTED`
exactly, derived by hand below.

Driver thread ``python:1`` (time ms, CPU us, frames outermost first):

- t=0, 100: ``start``: before the first step-loop frame, so setup;
- t=10, 300: ``start < star_evolve_step < set_hydro_vars_with_skips <
  [do_eos < get1_eos]``: the bracket is one native frame with an inlined
  call; innermost anchor ``do_eos`` gives ``eos``;
- t=11, 200: ``start < star_evolve_step < set_hydro_vars_with_skips <
  helper``: ``hydro_vars``;
- t=12, 125: ``do_struct_burn_mix < bcyclic_solve``: no root frame, so
  truncated; the inner anchor (``matrix``) beats the outer one (``solve``);
- t=13, 0: no CPU time, dropped;
- t=14, 25: ``start < star_evolve_step < mystery < memcpy``: no rule
  matches, unbucketed;
- t=30, 7: ``start``: after the last step-loop frame, so teardown.

Worker thread ``python:2``:

- t=12.5, 50: ``eos_dt_get``: truncated, no anchor; the ``spyres-eos``
  fallback gives ``eos``;
- t=13.5, 40: ``clone3 < 0x90``: the address has no symbol, unbucketed.

The profiler thread (process ``samply``) holds one sample of 999 us that is
left out. Step phase: t=10 to t=14, total 300 + 200 + 125 + 25 + 50 + 40 =
740 us: ``eos`` 350 (300 by anchor, 50 by fallback), ``hydro_vars`` 200,
``matrix`` 125, unbucketed 65, truncated 175.
"""

from __future__ import annotations

import gzip
import json
import pathlib
from typing import Any

RUST = 0
PYTHON = 1
LIBC = 2

LIBS = [
    {
        "name": "_rust.abi3.so",
        "debugName": "_rust.abi3.so",
        "breakpadId": "AA0",
    },
    {"name": "python3", "debugName": "python3", "breakpadId": "BB0"},
    {"name": "libc.so.6", "debugName": "libc.so.6", "breakpadId": "CC0"},
]

_ROOT = "/build/ws"

#: Symbol chains (innermost first) per library and address.
_CHAINS: dict[int, dict[int, list[list[Any]]]] = {
    RUST: {
        0x10: [
            [
                "star_evolve_step",
                f"{_ROOT}/crates/spyres-star/src/evolve/evolve.rs",
                1,
            ]
        ],
        0x20: [
            [
                "set_hydro_vars_with_skips",
                f"{_ROOT}/crates/spyres-star/src/hydro/vars.rs",
                2,
            ]
        ],
        0x30: [
            [
                "get1_eos",
                "cargo:index.crates.io-x:spyres-eos-0.1.0:src/a.rs",
                3,
            ],
            ["do_eos", f"{_ROOT}/crates/spyres-star/src/micro/micro.rs", 4],
        ],
        0x40: [["helper", f"{_ROOT}/crates/spyres-star/src/hydro/vars.rs", 5]],
        0x50: [
            [
                "bcyclic_solve",
                f"{_ROOT}/crates/spyres-mtx/src/bcyclic/solver.rs",
                6,
            ]
        ],
        0x60: [
            [
                "do_struct_burn_mix",
                f"{_ROOT}/crates/spyres-star/src/evolve/struct_burn_mix.rs",
                7,
            ]
        ],
        0x70: [["eos_dt_get", f"{_ROOT}/crates/spyres-eos/src/blend_dt.rs", 8]],
        0x80: [["mystery", "/elsewhere/src/x.rs", 9]],
    },
    PYTHON: {0x1: [["start", "", None]]},
    LIBC: {0x2: [["clone3", "", None]], 0x3: [["memcpy", "", None]]},
}

#: Samples per thread: (process, tid, [(time ms, cpu us, frames)]), frames
#: as (library, address), outermost first.
_THREADS: list[
    tuple[str, str, list[tuple[float, int, list[tuple[int, int]]]]]
] = [
    ("samply", "9", [(5.0, 999, [(LIBC, 0x2)])]),
    (
        "python",
        "1",
        [
            (0.0, 100, [(PYTHON, 0x1)]),
            (
                10.0,
                300,
                [(PYTHON, 0x1), (RUST, 0x10), (RUST, 0x20), (RUST, 0x30)],
            ),
            (
                11.0,
                200,
                [(PYTHON, 0x1), (RUST, 0x10), (RUST, 0x20), (RUST, 0x40)],
            ),
            (12.0, 125, [(RUST, 0x60), (RUST, 0x50)]),
            (13.0, 0, [(PYTHON, 0x1), (RUST, 0x10)]),
            (
                14.0,
                25,
                [(PYTHON, 0x1), (RUST, 0x10), (RUST, 0x80), (LIBC, 0x3)],
            ),
            (30.0, 7, [(PYTHON, 0x1)]),
        ],
    ),
    (
        "python",
        "2",
        [
            (12.5, 50, [(RUST, 0x70)]),
            (13.5, 40, [(LIBC, 0x2), (RUST, 0x90)]),
        ],
    ),
]

#: A bucket map for the synthetic profile.
MAP_TOML = """
schema = "spyres-profile-map/1"
engine = "test"
step_loop = [{ function = '(^|::)star_evolve_step' }]
roots = [{ lib = '^python' }, { lib = '^libc' }]

[[buckets]]
name = "eos"
show_times = "eos"
anchors = [{ function = '(^|::)do_eos$' }]
fallbacks = [{ file = '^crates/spyres-eos/' }]

[[buckets]]
name = "hydro_vars"
show_times = "hydro_vars"
anchors = [{ function = '(^|::)set_hydro_vars_with_skips$' }]

[[buckets]]
name = "matrix"
show_times = "matrix"
anchors = [{ file = '^crates/spyres-mtx/' }]

[[buckets]]
name = "solve"
show_times = "solve"
anchors = [{ function = '(^|::)do_struct_burn_mix$' }]
"""

#: Exact fold of :func:`profile` with :data:`MAP_TOML` (microseconds).
EXPECTED: dict[str, Any] = {
    "phases": {"setup": (1, 100), "steps": (6, 740), "teardown": (1, 7)},
    "buckets": {"eos": 350, "hydro_vars": 200, "matrix": 125, "solve": 0},
    "anchored": {"eos": 300, "hydro_vars": 200, "matrix": 125, "solve": 0},
    "unbucketed": 65,
    "truncated": 175,
    "threads": {"python:1": 650, "python:2": 90},
}


def profile() -> dict[str, Any]:
    """Return the synthetic processed profile."""
    threads = []
    for process, tid, samples in _THREADS:
        strings: list[str] = []
        funcs: dict[tuple[int, int], int] = {}
        frame_addr: list[int] = []
        frame_func: list[int] = []
        func_name: list[int] = []
        func_res: list[int] = []
        stacks: dict[tuple[int | None, int], int] = {}
        prefix: list[int | None] = []
        frame_of: list[int] = []
        s_stack, s_time, s_cpu = [], [], []
        for t, cpu, frames in samples:
            parent: int | None = None
            for lib, addr in frames:
                if (lib, addr) not in funcs:
                    funcs[(lib, addr)] = len(frame_addr)
                    strings.append(f"{addr:#x}")
                    func_name.append(len(strings) - 1)
                    func_res.append(lib)
                    frame_addr.append(addr)
                    frame_func.append(len(func_name) - 1)
                key = (parent, funcs[(lib, addr)])
                if key not in stacks:
                    stacks[key] = len(prefix)
                    prefix.append(parent)
                    frame_of.append(funcs[(lib, addr)])
                parent = stacks[key]
            s_stack.append(parent)
            s_time.append(t)
            s_cpu.append(cpu)
        threads.append(
            {
                "processName": process,
                "tid": tid,
                "stringArray": strings,
                "funcTable": {"name": func_name, "resource": func_res},
                # One resource per library, resource i -> library i.
                "resourceTable": {"lib": [0, 1, 2]},
                "frameTable": {"address": frame_addr, "func": frame_func},
                "stackTable": {"prefix": prefix, "frame": frame_of},
                "samples": {
                    "length": len(s_stack),
                    "stack": s_stack,
                    "time": s_time,
                    "threadCPUDelta": s_cpu,
                },
            }
        )
    return {"meta": {"interval": 2.0}, "libs": LIBS, "threads": threads}


def symbols() -> dict[str, dict[str, list[list[Any]]]]:
    """Return the sidecar ``libs`` table of :func:`profile`."""
    return {
        f"{LIBS[lib]['debugName']}/{LIBS[lib]['breakpadId']}": {
            f"{addr:#x}": chain for addr, chain in table.items()
        }
        for lib, table in _CHAINS.items()
    }


def write(path: pathlib.Path) -> None:
    """Write :func:`profile` gzipped to ``path``."""
    path.write_bytes(gzip.compress(json.dumps(profile()).encode()))
