# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage ``spyres-config/1`` inputs for ``spyres harness run --via-config``.

Imports only the Python standard library at module import time (and loads
:mod:`spyres.migrate.convert` lazily inside :func:`stage_case_config`) so
worker subprocesses and ``SO=0`` unit tests avoid pulling in ``spyres._rust``,
JAX, or Matplotlib.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re
import tomllib
from typing import Any

_EXTRAS_HEADER_RE = re.compile(r"^\s*\[(?:\s*stages\.)?extras\s*\]\s*$")
_SECTION_HEADER_RE = re.compile(r"^\s*\[.*\]\s*$")
_LANGUAGE_RE = re.compile(r"^(\s*language\s*=\s*).*$")
_STATUS_RE = re.compile(r"^(\s*status\s*=\s*).*$")
_HANDLER_RE = re.compile(r"^(\s*handler\s*=\s*).*$")
_SIDECAR_DIGEST_RE = re.compile(
    r'^(\s*config_sha256\s*=\s*)"[0-9a-f]{64}"(\s*)$', re.MULTILINE
)


@dataclasses.dataclass(frozen=True)
class StagedConfig:
    """Paths and provenance metadata for one converted harness case.

    Attributes:
        config_path: Written ``spyres.toml`` path inside the temporary staging
            directory.
        provenance_path: Written ``spyres.provenance.toml`` sidecar path.
        inputs_base_dir: Directory passed as ``inputs_base_dir`` so relative
            inlist/model/data paths resolve without mutating source inputs.
        config_sha256: Lowercase 64-hex SHA-256 of the written ``spyres.toml``.
        extras_activated: Whether an ``unported_fortran_stub`` block was bound
            to a live ported Python extras handler.
        extras_status: Resulting top-level ``extras.status`` value, if present.
    """

    config_path: pathlib.Path
    provenance_path: pathlib.Path
    inputs_base_dir: pathlib.Path
    config_sha256: str
    extras_activated: bool
    extras_status: str | None


def _default_repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[4]


def _toml_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rewrite_extras_block(
    lines: list[str], handler: str
) -> tuple[list[str], bool]:
    """Activate one ``[extras]`` block whose status is an unported stub."""
    text = "\n".join(lines)
    if "unported_fortran_stub" not in text:
        return lines, False
    out: list[str] = []
    saw_lang = False
    saw_status = False
    saw_handler = False
    changed = False
    header_idx = 0
    for idx, line in enumerate(lines):
        if idx == 0:
            header_idx = idx
            out.append(line)
            continue
        m_lang = _LANGUAGE_RE.match(line)
        if m_lang is not None:
            saw_lang = True
            new_line = f'{m_lang.group(1)}"python"'
            changed = changed or (new_line != line)
            out.append(new_line)
            continue
        m_status = _STATUS_RE.match(line)
        if m_status is not None and "unported_fortran_stub" in line:
            saw_status = True
            new_line = f'{m_status.group(1)}"active"'
            changed = changed or (new_line != line)
            out.append(new_line)
            continue
        m_handler = _HANDLER_RE.match(line)
        if m_handler is not None:
            saw_handler = True
            new_line = f"{m_handler.group(1)}{_toml_str(handler)}"
            changed = changed or (new_line != line)
            out.append(new_line)
            continue
        out.append(line)
    if not saw_status:
        return lines, False
    insert_at = header_idx + 1
    additions: list[str] = []
    if not saw_lang:
        additions.append('language = "python"')
    if not saw_handler:
        additions.append(f"handler = {_toml_str(handler)}")
    if additions:
        out[insert_at:insert_at] = additions
        changed = True
    return out, changed


def activate_python_extras_toml(
    config_toml: str,
    handler: str,
) -> tuple[str, bool]:
    """Bind stub ``[extras]`` blocks to a live ported Python handler.

    Only blocks declaring ``status = "unported_fortran_stub"`` are updated,
    preserving original ``fortran_source``, ``fortran_sha256``,
    ``detected_hooks``, and ``stub_path`` metadata for traceability.

    Args:
        config_toml: Serialized ``spyres-config/1`` TOML text.
        handler: Handler identifier written to ``extras.handler``.

    Returns:
        Tuple ``(updated_toml, changed)``.
    """
    eff_handler = handler.strip() or "python_extras"
    raw_lines = config_toml.splitlines()
    out_lines: list[str] = []
    i = 0
    any_changed = False
    while i < len(raw_lines):
        line = raw_lines[i]
        if _EXTRAS_HEADER_RE.match(line):
            j = i + 1
            while j < len(raw_lines) and not _SECTION_HEADER_RE.match(
                raw_lines[j]
            ):
                j += 1
            block, changed = _rewrite_extras_block(raw_lines[i:j], eff_handler)
            out_lines.extend(block)
            any_changed = any_changed or changed
            i = j
            continue
        out_lines.append(line)
        i += 1
    if not any_changed:
        return config_toml, False
    trailing = "\n" if config_toml.endswith("\n") else ""
    return "\n".join(out_lines) + trailing, True


def _update_sidecar_digest(provenance_toml: str, digest_hex: str) -> str:
    return _SIDECAR_DIGEST_RE.sub(
        lambda m: f'{m.group(1)}"{digest_hex}"{m.group(2)}',
        provenance_toml,
        count=1,
    )


def _resolve_convert_mesa_dir(
    mesa_dir: pathlib.Path | str | None,
) -> pathlib.Path | None:
    """MESA root the converter reads ``.defaults`` from.

    Without an explicit root this falls back to ``MESA_DIR`` and then to the
    cached MESA test inputs, the root the direct runners and the merge
    resets use (``#2234``). Without it the converter loses array and default
    information and names controls differently from a direct run, so a
    local ``--via-config`` run would differ from a CI run that sets
    ``MESA_DIR``.
    """
    raw = "" if mesa_dir is None else str(mesa_dir).strip()
    if not raw:
        from spyres.testing.harness import stage_resets

        return stage_resets.discover_defaults_root()
    return pathlib.Path(raw).expanduser().resolve()


def _extract_extras_status(config_toml: str) -> str | None:
    parsed: dict[str, Any] = tomllib.loads(config_toml)
    extras = parsed.get("extras")
    if isinstance(extras, dict):
        raw = extras.get("status")
        if isinstance(raw, str):
            return raw
    return None


def stage_case_config(
    case_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    suite: str,
    mesa_dir: pathlib.Path | str | None = None,
    inputs_base_dir: pathlib.Path | None = None,
    skip_optional: bool = True,
    allow_unsupported_controls: bool = False,
    extras_active: bool = False,
    extras_handler: str | None = None,
    repo_root: pathlib.Path | None = None,
) -> StagedConfig:
    """Convert ``case_dir`` to ``spyres-config/1`` inside ``out_dir``.

    Never mutates ``case_dir``. When ``extras_active`` is ``True`` (a live
    ported Python ``tests/case_extras`` handler was resolved for this case),
    stub ``[extras]`` metadata is rewritten to ``language = "python"`` and
    ``status = "active"`` with the sidecar SHA-256 updated to match. When
    ``extras_active`` is ``False``, ``status = "unported_fortran_stub"`` is
    left untouched so Rust loaders fail closed.

    Args:
        case_dir: Source MESA case directory (or writable staged copy).
        out_dir: Scratch directory where ``spyres.toml`` and its provenance
            sidecar are written.
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        mesa_dir: Optional MESA 26.4.1 root directory for ``.defaults``.
        inputs_base_dir: Explicit base directory passed to Rust for relative
            ``[inputs]`` paths (defaults to ``case_dir.resolve()``).
        skip_optional: Honor ``MESA_SKIP_OPTIONAL`` branches when converting.
        allow_unsupported_controls: Disable strict conversion rejection on
            diagnostic reruns.
        extras_active: Whether a live ported Python extras handler is bound.
        extras_handler: Identifier recorded in ``extras.handler`` when
            ``extras_active`` is ``True``.
        repo_root: Optional repository root override for control metadata.

    Returns:
        :class:`StagedConfig` describing the written config and base directory.
    """
    from spyres.migrate import convert

    eff_repo_root = repo_root if repo_root is not None else _default_repo_root()
    eff_mesa_dir = _resolve_convert_mesa_dir(mesa_dir)
    res = convert.convert_case(
        case_dir,
        mesa_dir=eff_mesa_dir,
        suite=suite,
        skip_optional=skip_optional,
        repo_root=eff_repo_root,
        validate=not allow_unsupported_controls,
    )
    config_toml = res.config_toml
    provenance_toml = res.provenance_toml
    extras_activated = False
    if extras_active:
        handler = extras_handler or "python_extras"
        config_toml, extras_activated = activate_python_extras_toml(
            config_toml, handler
        )
    digest_hex = hashlib.sha256(config_toml.encode("utf-8")).hexdigest()
    if extras_activated:
        provenance_toml = _update_sidecar_digest(provenance_toml, digest_hex)
    # Fail immediately if rewriting produced invalid TOML.
    tomllib.loads(config_toml)
    tomllib.loads(provenance_toml)

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "spyres.toml"
    prov_path = out_dir / "spyres.provenance.toml"
    cfg_path.write_text(config_toml, encoding="utf-8")
    prov_path.write_text(provenance_toml, encoding="utf-8")
    eff_base = (
        inputs_base_dir.resolve()
        if inputs_base_dir is not None
        else case_dir.resolve()
    )
    return StagedConfig(
        config_path=cfg_path,
        provenance_path=prov_path,
        inputs_base_dir=eff_base,
        config_sha256=digest_hex,
        extras_activated=extras_activated,
        extras_status=_extract_extras_status(config_toml),
    )
