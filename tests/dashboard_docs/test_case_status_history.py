# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the per-case status history and its docs page."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
from types import ModuleType

import pytest

from spyres.testing.harness import case_status_history as csh

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "docs" / "render_case_status_history.py"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


page = _load("render_case_status_history", SCRIPT)


def _baseline(verdicts: dict[str, str], wall: float = 0.0) -> str:
    rows = []
    for label, verdict in verdicts.items():
        suite, case = label.split("/")
        rows.append(
            {
                "suite": suite,
                "case": case,
                "verdict": verdict,
                "wall_time_sec": wall,
            }
        )
    return json.dumps({"summary": {}, "cases": rows}, indent=1) + "\n"


def _git(root: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_AUTHOR_DATE": "2026-11-20T00:00:00",
            "GIT_COMMITTER_DATE": "2026-11-20T00:00:00",
            "PATH": "/usr/bin:/bin",
        },
    )


def _commit(root: pathlib.Path, text: str, subject: str) -> None:
    path = root / csh.BASELINE_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", csh.BASELINE_REL.as_posix())
    _git(root, "commit", "-q", "-m", subject)


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository whose baseline changed verdicts twice in three commits."""
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, _baseline({"star/a": "declared gap (#1)"}), "start (#10)")
    _commit(
        tmp_path,
        _baseline({"star/a": "declared gap (#1)"}, wall=5.0),
        "numbers only (#11)",
    )
    _commit(
        tmp_path,
        _baseline({"star/a": "pass", "star/b": "no reference yet"}),
        "rebaseline (#12)",
    )
    (tmp_path / csh.TIMINGS_REL).write_text("", encoding="utf-8")
    return tmp_path


def test_history_keeps_only_commits_that_changed_a_verdict(
    repo: pathlib.Path,
) -> None:
    history = csh.build_history(repo)
    assert [e["ref"] for e in history["entries"]] == [10, 12]
    assert history["entries"][0]["changes"] == {"star/a": "declared gap (#1)"}
    assert history["entries"][1]["changes"] == {
        "star/a": "pass",
        "star/b": "no reference yet",
    }
    assert history["entries"][1]["date"] == "2026-11-20"
    assert csh.entry_verdicts(history)[-1] == {
        "star/a": "pass",
        "star/b": "no reference yet",
    }


def test_case_that_loses_its_row_is_recorded_as_removed(
    repo: pathlib.Path,
) -> None:
    _commit(repo, _baseline({"star/b": "pass"}), "drop a (#13)")
    history = csh.build_history(repo)
    assert history["entries"][-1]["changes"] == {
        "star/a": None,
        "star/b": "pass",
    }
    assert csh.entry_verdicts(history)[-1] == {"star/b": "pass"}


def test_shallow_clone_is_refused_with_an_error(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    shallow = tmp_path / "shallow"
    _git(
        tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)
    )
    with pytest.raises(csh.ShallowCloneError, match="shallow clone"):
        csh.build_history(shallow)
    assert page.main(["--repo-root", str(shallow), "--check"]) == 2


def test_verdict_symbols_follow_the_verdict_prefix() -> None:
    assert csh.verdict_symbol("pass") == "P"
    assert csh.verdict_symbol("pass (history only)") == "H"
    assert csh.verdict_symbol("declared gap (#154)") == "G"
    assert csh.verdict_symbol("scaffolding (#171)") == "S"
    assert csh.verdict_symbol("fail (step overrun)") == "F"
    assert csh.verdict_symbol("inconclusive (timeout)") == "I"
    assert csh.verdict_symbol("untested") == "U"
    assert csh.verdict_symbol("no reference yet") == "N"
    assert csh.verdict_symbol(None) == "."
    assert csh.verdict_symbol("something new") == "?"


def test_page_shows_each_case_timeline_beside_its_wall_times(
    repo: pathlib.Path,
) -> None:
    timings = repo / csh.TIMINGS_REL
    timings.write_text(
        "[[cases]]\n"
        'suite = "star"\ncase = "a"\nflex_status = "ok"\n'
        "flex_completed = true\nflex_wall_sec = 12.4\n"
        'mesa_status = "ok"\nmesa_wall_sec = 1234.0\n\n'
        "[[cases]]\n"
        'suite = "star"\ncase = "b"\nflex_status = "timeout"\n'
        "flex_completed = false\nflex_wall_sec = 3000.0\n",
        encoding="utf-8",
    )
    md = csh.render_markdown(
        csh.build_history(repo),
        timings,
        banner="<!-- x -->",
        blob_url="https://example.invalid/r/blob/main",
    )
    assert "| `star` | `a` | pass | `GP` | 1 | 1,234 | 12 |" in md
    assert "| `star` | `b` | no reference yet | `.N` | 1 | - | >= 3,000 |" in md
    assert "[#12](https://example.invalid/r/issues/12)" in md


def test_check_fails_when_a_new_rebaseline_is_not_on_the_page(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert page.main(["--repo-root", str(repo)]) == 0
    assert page.main(["--repo-root", str(repo), "--check"]) == 0
    _commit(repo, _baseline({"star/a": "declared gap (#3)"}), "regress (#14)")
    assert page.main(["--repo-root", str(repo), "--check"]) == 1
    assert "is out of date" in capsys.readouterr().err


def test_unparseable_baseline_commit_stops_the_history_with_an_error(
    repo: pathlib.Path,
) -> None:
    _commit(repo, "{not json", "broken (#15)")
    with pytest.raises(ValueError, match="not a readable baseline"):
        csh.build_history(repo)


def test_baseline_row_without_a_verdict_stops_the_history_with_an_error(
    repo: pathlib.Path,
) -> None:
    _commit(repo, '{"cases": [{"suite": "star", "case": "a"}]}', "x (#16)")
    with pytest.raises(ValueError, match="not a readable baseline"):
        csh.build_history(repo)


def test_missing_runtime_tracker_stops_the_page_with_an_error(
    repo: pathlib.Path,
) -> None:
    (repo / csh.TIMINGS_REL).unlink()
    with pytest.raises(FileNotFoundError, match="runtime tracker"):
        csh.render_markdown(
            csh.build_history(repo),
            repo / csh.TIMINGS_REL,
            banner="<!-- x -->",
            blob_url="https://example.invalid/r/blob/main",
        )
