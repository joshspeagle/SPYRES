# SPDX-License-Identifier: GPL-3.0-or-later
"""Read ``samply`` profiles and symbolicate them (``I0.5``, ``#2215``).

``samply record --save-only`` writes a Firefox-profiler "processed" profile
(``profile.json.gz``) holding raw addresses: each thread has a sample table
(stack index, time, CPU delta), a stack table (frame, prefix), a frame table
(address, function) and a function table pointing at a library. The saved
profile is not symbolicated.

Symbolication uses ``samply`` itself: ``samply load --no-open`` serves the
profiler's symbol API (``/symbolicate/v5``) for the libraries the profile
names, reading their symbol tables and DWARF line tables, and returns for
every address the chain of inlined functions with file and line.
:func:`symbolicate` asks for every address the profile uses and stores the
answer in a sidecar (``<profile>.symbols.json``, schema
:data:`SYMBOLS_SCHEMA`), so folding never needs the libraries again. The
``--unstable-presymbolicate`` sidecar of ``samply record`` is not used: it
keeps one inline chain per symbol rather than per address, which loses the
inlined component functions that the bucket map anchors on.

A sample is weighted by its thread's CPU time since the thread's previous
sample (``threadCPUDelta``, microseconds), so time a thread spends blocked
(the driver thread waiting for a ``rayon`` worker, for instance) carries no
weight. ``samply`` samples a thread only while it runs, so blocked time has
no stack and cannot be attributed; the gap before a thread's next sample is
not a usable stand-in, because parallel regions are much shorter than the
sampling interval and the next sample usually lands in later work.

``samply`` copies 32000 bytes of each sampled thread's stack and unwinds
from that copy, so a stack that runs through large frames ends early: its
innermost frames are right, its outermost frames are missing. The bucket
fold (:mod:`spyres.lab.profile.buckets`) reports how much CPU time such
truncated stacks carry.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import pathlib
import re
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

#: Schema tag of the symbol sidecar.
SYMBOLS_SCHEMA = "spyres-profile-symbols/1"

#: Addresses per symbolication request.
_BATCH = 4000

_TOKEN_RE = re.compile(r"127\.0\.0\.1%3A(?P<port>\d+)%2F(?P<token>[a-z0-9]+)")


@dataclasses.dataclass(frozen=True, order=True)
class Frame:
    """One (possibly inlined) function frame.

    Attributes:
        function: Function name as the symbolicator gives it (DWARF name
            for inlined frames, demangled symbol otherwise), or the raw
            ``0x...`` address when unresolved.
        file: Source path normalized by :func:`normalize_file` (empty when
            unknown).
        lib: Library file name (``_rust.abi3.so``, ``libc.so.6``, ...).
    """

    function: str
    file: str
    lib: str


_PATH_FORMS = (
    # Workspace sources, mapped or not.
    (re.compile(r"(?:^|[/:])(crates/[^:]+?)(?::[0-9a-f]{40})?$"), r"\1"),
    # Registry crates: on disk, mapped by samply, or as vendored into std.
    (
        re.compile(r"/registry/src/[^/]+/(?P<rest>.+)$"),
        r"registry/\g<rest>",
    ),
    (re.compile(r"^cargo:[^:]+:(?P<krate>[^:]+):(?P<rest>.+)$"), None),
    (
        re.compile(r"^/cargo/registry/[^/]+/(?P<rest>.+)$"),
        r"registry/\g<rest>",
    ),
    # The standard library: toolchain copy, remapped build path, or mapped.
    (
        re.compile(r"/rustlib/src/rust/library/(?P<rest>.+)$"),
        r"rustlib/\g<rest>",
    ),
    (
        re.compile(r"^/rustc/[0-9a-f]+/library/(?P<rest>.+)$"),
        r"rustlib/\g<rest>",
    ),
    (
        re.compile(
            r"^git:github\.com/rust-lang/rust:library/(?P<rest>.+?)(?::[0-9a-f]{40})?$"
        ),
        r"rustlib/\g<rest>",
    ),
)


def normalize_file(path: str | None) -> str:
    """Return a machine-independent form of a source path.

    The symbolicator reports a path as stored in the debug information or
    mapped by ``samply`` (``cargo:<registry>:<crate>:<path>``,
    ``git:github.com/rust-lang/rust:library/<path>:<commit>``, ...).
    Workspace sources become ``crates/<crate>/...``, registry crates
    ``registry/<crate-version>/...`` and the standard library
    ``rustlib/<path below library/>``; any other path keeps its last three
    components.

    Args:
        path: Source path from the symbolicator, or None.

    Returns:
        The normalized path, or ``""`` when ``path`` is empty.
    """
    if not path:
        return ""
    p = path.replace("\\", "/")
    for pattern, repl in _PATH_FORMS:
        m = pattern.search(p)
        if m is None:
            continue
        if repl is None:
            return f"registry/{m['krate']}/{m['rest']}"
        return m.expand(repl)
    return "/".join(p.split("/")[-3:])


def load_profile(path: pathlib.Path) -> dict[str, Any]:
    """Read a processed profile, gzipped or not.

    Args:
        path: ``profile.json.gz`` or ``profile.json``.

    Returns:
        The profile object.

    Raises:
        ValueError: If the file is not a processed profile.
    """
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    prof = json.loads(raw)
    if not isinstance(prof, dict) or "threads" not in prof:
        raise ValueError(f"{path}: not a processed profile")
    if "shared" in prof and "stringArray" not in prof["threads"][0]:
        raise ValueError(
            f"{path}: profiles with a shared string table are not supported"
        )
    return prof


def _lib_key(lib: Mapping[str, Any]) -> str:
    return f"{lib['debugName']}/{lib['breakpadId']}"


def native_frames(
    prof: Mapping[str, Any], thread: Mapping[str, Any]
) -> list[tuple[str | None, int | None, str]]:
    """Return ``(library key, address, name)`` for each frame of a thread.

    Args:
        prof: The profile.
        thread: One of its threads.

    Returns:
        One entry per frame-table row: the library key
        (``debugName/breakpadId``) and library-relative address, or
        ``(None, None, name)`` for a frame without a library.
    """
    libs = prof["libs"]
    strings = thread["stringArray"]
    ft, fu, rt = (
        thread["frameTable"],
        thread["funcTable"],
        thread["resourceTable"],
    )
    out: list[tuple[str | None, int | None, str]] = []
    for addr, func in zip(ft["address"], ft["func"], strict=True):
        name = strings[fu["name"][func]]
        res = fu["resource"][func]
        # A resource of -1 (or none) marks a frame without a library.
        lib_idx = None if res is None or res < 0 else rt["lib"][res]
        if lib_idx is None or addr is None or addr < 0:
            out.append((None, None, name))
        else:
            out.append((_lib_key(libs[lib_idx]), int(addr), name))
    return out


def profile_addresses(prof: Mapping[str, Any]) -> dict[str, set[int]]:
    """Return every library-relative address the profile uses, by library.

    Args:
        prof: The profile.

    Returns:
        Library key to the set of addresses.
    """
    want: dict[str, set[int]] = {}
    for thread in prof["threads"]:
        for key, addr, _ in native_frames(prof, thread):
            if key is not None and addr is not None:
                want.setdefault(key, set()).add(addr)
    return want


def _start_server(
    samply: str, profile: pathlib.Path, timeout_s: float
) -> tuple[subprocess.Popen[str], str]:
    proc = subprocess.Popen(
        [samply, "load", "--no-open", str(profile)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout_s
    seen = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        seen.append(line)
        m = _TOKEN_RE.search(line)
        if m:
            return proc, f"http://127.0.0.1:{m['port']}/{m['token']}"
    proc.kill()
    proc.wait()
    raise RuntimeError(
        "samply load did not report its symbol server: " + "".join(seen)
    )


def _post(url: str, body: Mapping[str, Any]) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def _chain(entry: Mapping[str, Any]) -> list[list[Any]]:
    """Return the innermost-first ``[function, file, line]`` chain."""
    if "function" not in entry:
        return []
    chain = [
        [i.get("function", "?"), i.get("file", ""), i.get("line")]
        for i in entry.get("inlines", [])
    ]
    chain.append([entry["function"], entry.get("file", ""), entry.get("line")])
    return chain


def symbolicate(
    profile: pathlib.Path,
    *,
    samply: str = "samply",
    out: pathlib.Path | None = None,
    timeout_s: float = 120.0,
) -> pathlib.Path:
    """Symbolicate every address of a profile into a sidecar.

    Args:
        profile: The saved profile.
        samply: The ``samply`` executable.
        out: Sidecar path; defaults to :func:`symbols_path`.
        timeout_s: How long to wait for the symbol server to start (s).

    Returns:
        The sidecar path. Its ``libs`` maps library key to ``{hex address:
        [[function, file, line], ...]}`` with the innermost frame first;
        addresses the symbolicator could not resolve are absent.
    """
    prof = load_profile(profile)
    want = profile_addresses(prof)
    out = out or symbols_path(profile)
    proc, base = _start_server(samply, profile, timeout_s)
    libs: dict[str, dict[str, list[list[Any]]]] = {}
    try:
        for key, addrs in sorted(want.items()):
            name, bid = key.rsplit("/", 1)
            table: dict[str, list[list[Any]]] = {}
            ordered = sorted(addrs)
            for i in range(0, len(ordered), _BATCH):
                chunk = ordered[i : i + _BATCH]
                body = {
                    "memoryMap": [[name, bid]],
                    "stacks": [[[0, a] for a in chunk]],
                }
                res = _post(f"{base}/symbolicate/v5", body)
                for addr, entry in zip(
                    chunk, res["results"][0]["stacks"][0], strict=True
                ):
                    chain = _chain(entry)
                    if chain:
                        table[f"{addr:#x}"] = chain
            libs[key] = table
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    doc = {"schema": SYMBOLS_SCHEMA, "profile": profile.name, "libs": libs}
    out.write_text(json.dumps(doc, sort_keys=True))
    return out


def symbols_path(profile: pathlib.Path) -> pathlib.Path:
    """Return the default sidecar path of a profile."""
    name = profile.name
    for suffix in (".json.gz", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return profile.with_name(name + ".symbols.json")


def load_symbols(path: pathlib.Path) -> dict[str, dict[str, list[list[Any]]]]:
    """Read a symbol sidecar written by :func:`symbolicate`.

    Raises:
        ValueError: If the schema tag is not :data:`SYMBOLS_SCHEMA`.
    """
    doc = json.loads(path.read_text())
    if doc.get("schema") != SYMBOLS_SCHEMA:
        raise ValueError(f"{path}: not a {SYMBOLS_SCHEMA} sidecar")
    libs: dict[str, dict[str, list[list[Any]]]] = doc["libs"]
    return libs


@dataclasses.dataclass(frozen=True)
class Sample:
    """One on-CPU sample.

    Attributes:
        time_ms: Sample time (profile milliseconds).
        cpu_us: CPU time of the thread since its previous sample
            (microseconds).
        stack: Frames, innermost first.
        thread: ``"<process name>:<tid>"`` of the sampled thread.
    """

    time_ms: float
    cpu_us: int
    stack: tuple[Frame, ...]
    thread: str


def _expander(
    prefix: Sequence[int | None],
    frame_of: Sequence[int],
    frames: Sequence[tuple[Frame, ...]],
) -> Callable[[int], tuple[Frame, ...]]:
    """Return a memoized map from stack index to innermost-first frames.

    Args:
        prefix: Stack table ``prefix`` column (parent stack, or None).
        frame_of: Stack table ``frame`` column.
        frames: Expanded frames of each frame-table row.
    """
    memo: dict[int, tuple[Frame, ...]] = {}

    def expand(idx: int) -> tuple[Frame, ...]:
        pending: list[int] = []
        i: int | None = idx
        while i is not None and i not in memo:
            pending.append(i)
            i = prefix[i]
        tail = () if i is None else memo[i]
        for j in reversed(pending):
            tail = frames[frame_of[j]] + tail
            memo[j] = tail
        return memo[idx]

    return expand


def iter_samples(
    prof: Mapping[str, Any],
    symbols: Mapping[str, Mapping[str, list[list[Any]]]],
    *,
    exclude_processes: Iterable[str] = ("samply",),
) -> list[Sample]:
    """Expand every on-CPU sample into its innermost-first frame stack.

    Each native frame becomes its inline chain from ``symbols``; a frame
    with no symbol entry becomes one frame named by the profile (usually
    its raw address). Equal stacks share one tuple.

    Args:
        prof: The profile.
        symbols: Sidecar ``libs`` from :func:`load_symbols`.
        exclude_processes: Process names left out (the profiler itself).

    Returns:
        The samples with a stack and a positive CPU delta, thread by thread
        in time order.
    """
    skip = set(exclude_processes)
    out: list[Sample] = []
    for thread in prof["threads"]:
        if thread.get("processName") in skip:
            continue
        label = f"{thread.get('processName')}:{thread.get('tid')}"
        frames: list[tuple[Frame, ...]] = []
        for key, addr, name in native_frames(prof, thread):
            lib = "" if key is None else key.rsplit("/", 1)[0]
            chain = None
            if key is not None and addr is not None:
                chain = symbols.get(key, {}).get(f"{addr:#x}")
            if chain:
                frames.append(
                    tuple(
                        Frame(f, normalize_file(fl), lib) for f, fl, _ in chain
                    )
                )
            else:
                frames.append((Frame(name, "", lib),))
        st = thread["stackTable"]
        expand = _expander(st["prefix"], st["frame"], frames)
        s = thread["samples"]
        deltas = s.get("threadCPUDelta") or [None] * s["length"]
        for stack, t, d in zip(s["stack"], s["time"], deltas, strict=True):
            if stack is None or not d or d <= 0:
                continue
            out.append(Sample(float(t), int(d), expand(stack), label))
    return out


__all__ = [
    "SYMBOLS_SCHEMA",
    "Frame",
    "Sample",
    "iter_samples",
    "load_profile",
    "load_symbols",
    "native_frames",
    "normalize_file",
    "profile_addresses",
    "symbolicate",
    "symbols_path",
]
