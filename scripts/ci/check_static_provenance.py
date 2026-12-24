# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that direct and ``--via-config`` runs load the same controls.

For every case of the end-to-end manifest this builds, without evolving a
star, the run record a direct run would hold before its first step (the
inlist walk plus stage-boundary ``.defaults`` resets) and the run record a
``--via-config`` run would hold (the converted config's load events), each
through the code path the harness uses for that case, and compares them with
the provenance rules of :mod:`compare_acceptance_campaigns` (``#2234``).

Multi-stage star cases follow the harness: a case whose ``do_one`` parts
share a ``LOGS`` directory runs one part at a time, each converted on its
own, and the per-part records are merged by
:func:`spyres.testing.harness.run_record_gate.merge_stage_run_records`; any
other star case runs whole.

Runtime writes are outside this check: they need a real run.

Usage::

    python scripts/ci/check_static_provenance.py --suite star --part 1/4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import tempfile
import tomllib
from typing import Any

_REPO = pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO / "src", _REPO / "scripts" / "ci"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compare_acceptance_campaigns as cac  # noqa: E402

from spyres.testing.harness import (  # noqa: E402
    _stage_logs_runner as slr,
)
from spyres.testing.harness import (  # noqa: E402
    config_stage,
    run_record_gate,
    stage_resets,
)

MANIFEST = _REPO / "benchmarks" / "history_harness" / "case_manifest.toml"
SUITES = ("star", "binary", "astero")


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """Outcome of one case."""

    suite: str
    case: str
    mismatches: tuple[str, ...]
    errors: tuple[str, ...]
    compared: int

    @property
    def ok(self) -> bool:
        """Whether the two modes agree and neither record has errors."""
        return not self.mismatches and not self.errors


def manifest_cases(suite: str | None = None) -> list[tuple[str, str]]:
    """``(suite, case)`` pairs of the end-to-end manifest, in file order."""
    data = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
    return [
        (str(c["suite"]), str(c["case"]))
        for c in data["cases"]
        if suite is None or c["suite"] == suite
    ]


def _rust() -> Any:
    from spyres import _rust

    return _rust


def _static(
    suite: str,
    mode: str,
    path: pathlib.Path,
    *,
    inlist: str | None = None,
    inputs_base_dir: pathlib.Path | None = None,
    skip_optional: bool = True,
) -> dict[str, Any]:
    text = _rust().static_run_record_json(
        suite,
        mode,
        str(path),
        inlist=inlist,
        inputs_base_dir=None
        if inputs_base_dir is None
        else str(inputs_base_dir),
        skip_optional=skip_optional,
    )
    rec: dict[str, Any] = json.loads(text)
    return rec


def _convert(
    case_dir: pathlib.Path,
    out_dir: pathlib.Path,
    suite: str,
    mesa_root: pathlib.Path,
    *,
    skip_optional: bool,
) -> pathlib.Path:
    # `extras_active=True` lets cases with ported extras load; the extras
    # block carries no control values.
    staged = config_stage.stage_case_config(
        case_dir,
        out_dir,
        suite=suite,
        mesa_dir=mesa_root,
        inputs_base_dir=case_dir,
        skip_optional=skip_optional,
        extras_active=True,
        extras_handler="static_check",
    )
    return staged.config_path


def _star_records(
    case_dir: pathlib.Path,
    mesa_root: pathlib.Path,
    tmp: pathlib.Path,
    lookup: stage_resets.DefaultsLookup,
    *,
    skip_optional: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Direct and config records of a star case, as the harness runs it
    (``_stage_logs_runner.run_star_case_with_stage_logs``)."""
    groups: list[tuple[list[tuple[str, str]], str, str, str | None, str]] = []
    pending: list[tuple[str, str]] = []
    for op, a1, a2, rn_logs in slr._parse_rn_with_logs_dirs(
        case_dir, skip_optional
    ):
        if op == "cp":
            pending.append((a1, a2))
        elif op == "do_one":
            eff = slr._effective_stage_logs_dir(case_dir, a1, rn_logs)
            groups.append((pending, a1, a2, rn_logs, eff))
            pending = []
    whole = (
        (case_dir / "inlist_multi_stars_job").is_file()
        or len(groups) <= 1
        or len({g[4] for g in groups}) == len(groups)
    )
    if whole:
        direct = _static(
            "star", "direct", case_dir, skip_optional=skip_optional
        )
        cfg = _convert(
            case_dir,
            tmp / "cfg",
            "star",
            mesa_root,
            skip_optional=skip_optional,
        )
        config = _static("star", "config", cfg, inputs_base_dir=case_dir)
        return direct, config
    staged = slr._stage_case_tree(case_dir, tmp / "stage")
    direct_parts: list[tuple[str, dict[str, Any]]] = []
    config_parts: list[tuple[str, dict[str, Any]]] = []
    for idx, (cps, inlist, out_mod, rn_logs, _eff) in enumerate(groups, 1):
        (staged / "rn").write_text(
            slr._single_stage_rn_text(cps, inlist, out_mod, rn_logs),
            encoding="utf-8",
        )
        label = f"part_{idx:02d}"
        direct_parts.append(
            (label, _static("star", "direct", staged, inlist=inlist))
        )
        # The harness converts each part with `skip_optional=False`.
        cfg = _convert(
            staged, tmp / f"cfg_{idx}", "star", mesa_root, skip_optional=False
        )
        config_parts.append(
            (label, _static("star", "config", cfg, inputs_base_dir=staged))
        )
    merge = run_record_gate.merge_stage_run_records
    return (
        merge(direct_parts, defaults_lookup=lookup),
        merge(config_parts, defaults_lookup=lookup),
    )


def check_case(
    suite: str,
    case: str,
    inputs_root: pathlib.Path,
    mesa_root: pathlib.Path,
    *,
    skip_optional: bool = True,
    lookup: stage_resets.DefaultsLookup | None = None,
) -> CaseResult:
    """Compare the load-time records of one case's two modes.

    Args:
        suite: ``"star"``, ``"binary"`` or ``"astero"``.
        case: Test-suite case name.
        inputs_root: Root holding ``<suite>/test_suite/<case>``.
        mesa_root: MESA root holding ``*/defaults``.
        skip_optional: Skip optional ``rn`` parts, as the harness default.
        lookup: ``.defaults`` lookup for the merge (built when ``None``).

    Returns:
        The mismatching keys under the comparator's rules and any errors.
    """
    case_dir = inputs_root / suite / "test_suite" / case
    eff_lookup = lookup or stage_resets.mesa_defaults_lookup(mesa_root)
    try:
        with tempfile.TemporaryDirectory(prefix="spyres_static_") as tmp:
            if suite == "star":
                direct, config = _star_records(
                    case_dir,
                    mesa_root,
                    pathlib.Path(tmp),
                    eff_lookup,
                    skip_optional=skip_optional,
                )
            else:
                direct = _static(suite, "direct", case_dir)
                cfg = _convert(
                    case_dir,
                    pathlib.Path(tmp) / "cfg",
                    suite,
                    mesa_root,
                    skip_optional=skip_optional,
                )
                config = _static(suite, "config", cfg, inputs_base_dir=case_dir)
    except Exception as exc:  # reported per case
        return CaseResult(suite, case, (), (f"{type(exc).__name__}: {exc}",), 0)
    errors = tuple(
        f"{mode}: {err}"
        for mode, rec in (("direct", direct), ("config", config))
        for err in rec.get("errors", [])
    )
    d_view = cac._provenance_view(direct["provenance"])
    c_view = cac._provenance_view(config["provenance"])
    bad = cac._provenance_mismatches(d_view, c_view, other_is_via_config=True)
    return CaseResult(suite, case, tuple(bad), errors, len(d_view.effective))


def _part(items: list[Any], spec: str) -> list[Any]:
    num, _, den = spec.partition("/")
    i, n = int(num), int(den)
    if not 1 <= i <= n:
        raise SystemExit(f"--part {spec}: expected i/n with 1 <= i <= n")
    return items[i - 1 :: n]


def main(argv: list[str] | None = None) -> int:
    """Run the check over a suite (or one part of it); exit 1 on failure."""
    from spyres.data import fetch

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", choices=SUITES, default=None)
    p.add_argument("--part", default="1/1", help="i/n: every n-th case")
    p.add_argument("--case", action="append", default=[])
    p.add_argument("--json-out", default=None)
    ns = p.parse_args(argv)
    mesa_root = stage_resets.discover_defaults_root()
    if mesa_root is None:
        raise SystemExit("no MESA root with */defaults (set MESA_DIR)")
    inputs_root = pathlib.Path(fetch.resolve_mesa_test_inputs_dir())
    cases = manifest_cases(ns.suite)
    if ns.case:
        cases = [c for c in cases if c[1] in set(ns.case)]
    cases = _part(cases, ns.part)
    lookup = stage_resets.mesa_defaults_lookup(mesa_root)
    results = [
        check_case(s, c, inputs_root, mesa_root, lookup=lookup)
        for s, c in cases
    ]
    for r in results:
        status = "ok" if r.ok else "FAIL"
        print(f"{status} {r.suite}/{r.case} controls={r.compared}", end="")
        if r.mismatches:
            print(f" mismatches={list(r.mismatches)}", end="")
        if r.errors:
            print(f" errors={list(r.errors)[:3]}", end="")
        print()
    failed = [r for r in results if not r.ok]
    print(f"{len(results) - len(failed)}/{len(results)} cases agree")
    if ns.json_out:
        pathlib.Path(ns.json_out).write_text(
            json.dumps([dataclasses.asdict(r) for r in results], indent=1),
            encoding="utf-8",
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
