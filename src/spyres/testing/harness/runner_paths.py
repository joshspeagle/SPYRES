# SPDX-License-Identifier: GPL-3.0-or-later
"""Case-directory resolution, history discovery, and telemetry extraction."""

from __future__ import annotations

import importlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

from spyres import _dispatch, _rust
from spyres.data import fetch
from spyres.testing.compare import history_types
from spyres.testing.harness import _trace_types


def resolve_effective_numerics_mode(
    numerics_mode: str | None = None,
) -> str:
    """Resolve effective ``"strict"``/``"fast"`` mode from arg, env, or process.

    Args:
        numerics_mode: Optional explicit mode override (``"strict"`` or
            ``"fast"``). When ``None``, inspects ``SPYRES_NUMERICS_MODE``
            and falls back to :func:`spyres.get_numerics_mode`.

    Returns:
        Canonical lowercase mode string (``"strict"`` or ``"fast"``).

    Raises:
        ValueError: If ``numerics_mode`` or ``SPYRES_NUMERICS_MODE`` is not
            ``"strict"`` or ``"fast"``.
    """
    if numerics_mode is not None:
        return _dispatch.validate_numerics_mode(numerics_mode)
    env_raw = os.environ.get("SPYRES_NUMERICS_MODE", "").strip()
    if env_raw:
        return _dispatch.validate_numerics_mode(
            env_raw, label="SPYRES_NUMERICS_MODE"
        )
    return _dispatch.validate_numerics_mode(
        str(_dispatch.get_numerics_mode()), label="active numerics_mode"
    )


def resolve_mesa_test_root(
    mesa_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Locate and validate the unpacked MESA test-suite root directory.

    Args:
        mesa_dir: Optional explicit root directory path.

    Returns:
        Resolved ``pathlib.Path`` containing ``star/test_suite``.

    Raises:
        FileNotFoundError: If the resolved directory does not contain
            ``star/test_suite``.
    """
    cand = fetch.resolve_mesa_test_inputs_dir(mesa_dir)
    if (cand / "star" / "test_suite").is_dir():
        return cand
    if mesa_dir is None:
        fallback = (
            pathlib.Path.home() / ".cache" / "spyres" / "mesa_test_inputs"
        )
        if (fallback / "star" / "test_suite").is_dir():
            return fallback.resolve()
    msg = (
        f"MESA test inputs not found at {cand}; set MESA_DIR or run "
        "'spyres data fetch --include-test-inputs'"
    )
    raise FileNotFoundError(msg)


def resolve_case_dir(
    suite: str,
    case_or_path: str,
    mesa_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Resolve a case name or filesystem path to an existing directory.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_or_path: Case directory name (such as ``"1.3M_ms_high_Z"``) or
            explicit directory path.
        mesa_dir: Optional MESA test-inputs root override.

    Returns:
        Resolved ``pathlib.Path`` to the case directory. For a case name whose
        manifest entry declares ``[[cases.regenerated_inputs]]``, a staged
        copy with those files replaced (``#866``); an explicit
        directory path is returned as given.

    Raises:
        FileNotFoundError: If the target case directory does not exist, the
            case manifest is not found, or a declared regenerated input is
            missing.
        ValueError: If a regenerated input's SHA-256 differs from the
            manifest.
    """
    direct = pathlib.Path(case_or_path)
    if direct.is_dir() and (
        (direct / "rn").is_file() or any(direct.glob("inlist*"))
    ):
        return direct.resolve()
    base = resolve_mesa_test_root(mesa_dir)
    target = base / suite / "test_suite" / case_or_path
    if not target.is_dir():
        raise FileNotFoundError(f"missing {suite} case directory: {target}")
    target = target.resolve()
    try:
        from spyres.testing.harness import case_manifest, regenerated_inputs
    except ImportError as exc:
        raise FileNotFoundError(
            f"case manifest unavailable in runtime install for "
            f"{suite}/{case_or_path}; pass the case directory path directly"
        ) from exc
    manifest_path = case_manifest.default_manifest_path()
    if not manifest_path.is_file():
        # Without the manifest nothing says whether the case replaces a
        # shipped input (#866), so the shipped directory is not a
        # safe answer.
        raise FileNotFoundError(
            f"case manifest not found at {manifest_path}: cannot tell "
            f"whether {suite}/{case_or_path} declares regenerated inputs; "
            "run from a SPYRES checkout or pass the case directory path"
        )
    entry = (
        case_manifest.load_case_manifest(manifest_path)
        .by_key()
        .get((suite, case_or_path))
    )
    if entry is None or not entry.regenerated_inputs:
        return target
    return regenerated_inputs.stage_case_dir(
        suite, target, entry.regenerated_inputs, case_manifest.repo_root()
    )


def _proc_rss_kb(pid: int) -> int:
    status_file = pathlib.Path(f"/proc/{pid}/status")
    if status_file.is_file():
        try:
            for line in status_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
        except (OSError, ValueError, IndexError):
            return 0
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out) if out else 0
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def proc_rss_gb(pid: int) -> float:
    """Return the resident set size of ``pid`` in gigabytes (``GB``).

    Args:
        pid: Operating-system process identifier.

    Returns:
        Resident memory in ``GB`` (``0.0`` if the process has exited).
    """
    return _proc_rss_kb(pid) / 1.0e6


#: Seconds between polls of a running case by its monitor (``#554``).
MONITOR_INTERVAL_SEC = 10.0


#: File names of the per-track ``astero`` search histories (``#430``).
RUN_TRACK_GLOB = "sample_[0-9][0-9][0-9][0-9]_history.data"


RUN_TRACK_RE = re.compile(r"^sample_(\d{4})_history\.data$")


def stage_model_numbers(rep: dict[str, Any]) -> tuple[int, ...]:
    """Return the model number at the end of each stage of a trace report.

    Args:
        rep: Report of a ``star`` trace (``stages[*].model_number``).

    Returns:
        The per-stage model numbers; empty for reports without stages.
    """
    return tuple(
        int(st["model_number"])
        for st in rep.get("stages", ())
        if "model_number" in st
    )


#: File-system timestamps trail ``time.time_ns()`` by a few milliseconds.
_MTIME_SLACK_NS = 2_000_000_000


def stage_progress(
    suite: str,
    case_dir: pathlib.Path,
    skip_optional: bool,
    started_ns: int,
    completed: tuple[int, ...] | None,
) -> tuple[int, int | None]:
    """Return the stages of a ``star`` case and the stage a run ended in.

    A run that returned its report names its stages itself. A run cut off by
    a budget or an error did not, so the stage is read from the stage output
    models of the ``rn`` script: stage ``k`` is complete when its ``.mod``
    was written after the run started (within a 2 s timestamp slack), and
    the run ended in the first stage whose declared ``.mod`` is missing or
    older.

    Args:
        suite: Suite name; only ``"star"`` has stages.
        case_dir: Upstream case directory holding the stage output models.
        skip_optional: Whether the run skipped the optional stages.
        started_ns: Wall-clock start of the run (``time.time_ns()``).
        completed: Model number at the end of each completed stage from the
            run report, or ``None`` when the run returned no report.

    Returns:
        ``(stages_total, stage_reached)``. ``stages_total`` is ``0`` for a
        case with at most one stage, and ``stage_reached`` is the 1-based
        stage the run ended in, or ``None`` when the run does not establish
        it (a stage without a declared output model decides nothing).
    """
    if suite != "star":
        return 0, None
    try:
        rn = _rust.star_parse_rn_stages(str(case_dir), skip_optional)
    except (ValueError, RuntimeError, OSError):
        return 0, None
    stages = [st for st in rn if st[0] == "do_one"]
    total = len(stages)
    if total <= 1:
        return 0, None
    if completed is not None:
        return total, min(len(completed), total) if completed else total
    for idx, (_, _, out_mod) in enumerate(stages):
        if not out_mod:
            return total, None
        written = case_dir / out_mod
        try:
            fresh = written.stat().st_mtime_ns >= started_ns - _MTIME_SLACK_NS
        except OSError:
            fresh = False
        if not fresh:
            return total, idx + 1
    return total, total


def _opt_int(value: Any) -> int | None:
    """Return ``int(value)``, or ``None`` when the run report has no value."""
    return None if value is None else int(value)


def _sole_history(out_target: pathlib.Path) -> bool:
    """Return whether exactly one ``history.data`` exists under the output.

    A partial history decides nothing when several stages wrote their own
    file, because the final comparison reads the last one.
    """
    if not out_target.is_dir():
        return False
    return (
        sum(
            1
            for p in out_target.rglob("history.data")
            if "stage_logs" not in p.relative_to(out_target).parts
        )
        == 1
    )


#: Bytes read from the end of a history file to find its last row.
_TAIL_BYTES = 65536


#: Run status of a case stopped by the step cap (``#640``).
STEP_OVERRUN_STATUS = "step_overrun"


numbered_track_files = _trace_types.numbered_track_files


def history_model_span(path: pathlib.Path) -> tuple[int, int] | None:
    """Return the first and last ``model_number`` of a history file.

    Reads only the column-name line (line 6 of MESA's six-line header), the
    first data row and the end of the file, so polling a long history stays
    cheap. A row still being written (no trailing newline) is ignored.

    Args:
        path: A ``history.data`` or ``binary_history.data`` file.

    Returns:
        ``(first, last)`` model numbers, or ``None`` when the file has no
        ``model_number`` column or no complete data row yet.
    """

    def model_of(line: bytes, names: list[bytes], col: int) -> int | None:
        fields = line.split()
        if len(fields) != len(names):
            return None
        try:
            return round(float(fields[col]))
        except ValueError:
            return None

    try:
        with path.open("rb") as fh:
            header = [fh.readline() for _ in range(6)]
            names = header[5].split()
            if b"model_number" not in names:
                return None
            col = names.index(b"model_number")
            body_start = fh.tell()
            first_line = fh.readline()
            size = path.stat().st_size
            fh.seek(max(body_start, size - _TAIL_BYTES))
            tail = fh.read()
    except (OSError, IndexError):
        return None
    if not first_line.endswith(b"\n"):
        return None
    first = model_of(first_line, names, col)
    if first is None:
        return None
    for line in reversed(tail.split(b"\n")[:-1]):
        last = model_of(line, names, col)
        if last is not None:
            return first, last
    return None


def history_steps(path: pathlib.Path) -> int | None:
    """Return the steps a history records: last minus first model, plus one.

    A stage that starts from a loaded model writes its first row at the
    loaded model number plus one, so this counts the steps of that stage
    alone (``#640``).

    Args:
        path: A ``history.data`` or ``binary_history.data`` file.

    Returns:
        The step count, or ``None`` when the file has no complete row.
    """
    span = history_model_span(path)
    return None if span is None else span[1] - span[0] + 1


def _clear_stale_history_outputs(
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> None:
    if not is_logs_dir:
        out_target.unlink(missing_ok=True)
        return
    if not out_target.is_dir():
        return
    stage_logs_dir = out_target / "stage_logs"
    if stage_logs_dir.is_dir():
        shutil.rmtree(stage_logs_dir)
    for name in (
        "history.data",
        history_types.MAP_HISTORY_NAME,
        "binary_history.data",
        RUN_TRACK_GLOB,
    ):
        for stale in out_target.rglob(name):
            if stale.is_file():
                stale.unlink(missing_ok=True)


def clear_stale_artifact_outputs(out_target: pathlib.Path) -> None:
    """Remove stale non-history outputs under ``out_target`` before a run."""
    if not out_target.is_dir():
        return
    for sub in ("photos", "photos1", "photos2", "outputs", "tracks", "nets"):
        sub_dir = out_target / sub
        if sub_dir.is_dir():
            shutil.rmtree(sub_dir)
    for pattern in (
        "*.mod",
        "*.photo",
        ".temp_net",
        "map.data",
        "freqs.dat",
        "entropy.dat",
        "7B_2nd_crossing.data",
        "profiles.index",
        "*prof*.data",
        "adipls-status.log",
        "adipls.stdout",
        "agsm.mesa",
        "fort.*",
        "ttt.adipls.*",
    ):
        for stale in out_target.rglob(pattern):
            if stale.is_file():
                stale.unlink(missing_ok=True)


def locate_track_histories(
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> tuple[pathlib.Path, ...]:
    """Locate the per-track histories of an ``astero`` search run (``#430``).

    The ``astero`` driver writes every track it evolves to
    ``tracks/sample_NNNN_history.data``, numbering tracks from 1 in
    evaluation order whether or not the search accepted them, while MESA
    keeps only the last track in ``LOGS/history.data`` and keeps
    ``outputs/`` free of extra non-MESA files.

    Args:
        out_target: Output file or root directory passed to the tracer.
        is_logs_dir: True when ``out_target`` is a directory root.

    Returns:
        Track histories ordered by track number; empty when there are none.

    Raises:
        ValueError: If track histories sit in more than one directory or
            their numbers are not exactly ``1..N``.
    """
    if not is_logs_dir or not out_target.is_dir():
        return ()
    dirs = {p.parent for p in out_target.rglob(RUN_TRACK_GLOB) if p.is_file()}
    if not dirs:
        return ()
    if len(dirs) > 1:
        raise ValueError(
            f"track histories in {len(dirs)} directories under {out_target}"
        )
    return numbered_track_files(dirs.pop(), RUN_TRACK_RE)


def locate_written_history(
    suite: str,
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> pathlib.Path | None:
    """Locate the emitted history file, including partial interrupted tracks.

    Selects the most recently modified history file under ``out_target`` so
    multi-stage cases whose final stage uses a custom ``log_directory`` win
    over preliminary stages.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        out_target: Output file or root directory passed to the tracer.
        is_logs_dir: True when ``out_target`` is a directory root.

    Returns:
        Path to the non-empty history file if present, else ``None``.
    """
    if not is_logs_dir:
        if out_target.is_file() and out_target.stat().st_size > 0:
            return out_target
        return None
    if not out_target.is_dir():
        return None

    if suite == "binary":
        primary = out_target / "binary_history.data"
        pattern = "binary_history.data"
    else:
        primary = out_target / "LOGS" / "history.data"
        pattern = "history.data"

    candidates = [
        p
        for p in out_target.rglob(pattern)
        if p.is_file()
        and p.stat().st_size > 0
        and not p.name.startswith("sample_")
        and "stage_logs" not in p.relative_to(out_target).parts
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda p: (p.stat().st_mtime_ns, p == primary),
    )


def _extract_run_history_telemetry(
    hist: pathlib.Path | None,
    suite: str,
) -> tuple[int, int | None, int | None, float | None]:
    """Return ``(rows, retries, iters_sum, mean_iters)`` from ``hist``."""
    if hist is None or not hist.is_file():
        return 0, None, None, None
    try:
        tbl = history_types.load_run_history(hist)
    except (ValueError, OSError):
        return 0, None, None, None
    stats = history_types.extract_history_run_stats(tbl, suite)
    retries = stats.retries
    iters_sum = stats.iters_sum
    mean_iters = stats.mean_iters
    if suite == "binary" and (retries is None or iters_sum is None):
        logs1 = hist.parent / "LOGS1" / "history.data"
        if logs1.is_file():
            try:
                c_tbl = history_types.load_history_file(logs1)
                c_stats = history_types.extract_history_run_stats(c_tbl, "star")
                if retries is None:
                    retries = c_stats.retries
                if iters_sum is None:
                    iters_sum = c_stats.iters_sum
                    mean_iters = c_stats.mean_iters
            except (ValueError, OSError):
                pass
    return tbl.num_rows, retries, iters_sum, mean_iters


def load_extras_factory(spec: str | None) -> Any:
    """Resolve an ``'module.path:callable'`` test-side extras factory spec."""
    raw = (spec or "").strip()
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError(
            f"extras_factory must use 'module:callable' syntax, got {spec!r}"
        )
    mod_name, attr_name = raw.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        candidates = [
            pathlib.Path.cwd(),
            pathlib.Path(__file__).resolve().parents[4],
        ]
        for cand in candidates:
            if (cand / "tests").is_dir():
                s_cand = str(cand)
                if s_cand not in sys.path:
                    sys.path.insert(0, s_cand)
        mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
