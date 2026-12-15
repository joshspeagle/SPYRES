# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the dashboard GitHub collector and the super-trackers (`#174`).

GitHub caps a parent issue at 100 sub-issues, so the trackers sit under
super-trackers (`#725` Work, `#726` Parity, `#727` Deferred). The collector
reads the deferred register from every child tracker of `#727`. The tests
replace the GitHub API with a fake, so they run without a network.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from spyres.testing.dashboard import _github as gh
from spyres.testing.harness import known_gaps_gate


def _issue(
    num: int, labels: tuple[str, ...] = (), state: str = "open", body: str = ""
) -> dict[str, Any]:
    return {
        "number": num,
        "title": f"issue {num}",
        "state": state,
        "labels": [{"name": n} for n in labels],
        "body": body,
    }


def _row(num: int) -> str:
    return f"| #{num} | upstream location | desc |"


BUG = ("deferred", "upstream-bug")


def test_super_tracker_constants_name_the_three_super_trackers() -> None:
    """The super-tracker numbers live in three constants."""
    assert (
        gh.WORK_SUPER_TRACKER,
        gh.PARITY_SUPER_TRACKER,
        gh.DEFERRED_SUPER_TRACKER,
    ) == (725, 726, 727)


def test_backlog_unions_rows_of_every_child_register_body() -> None:
    """A row in any child tracker's table registers its issue."""
    issues = {
        n: _issue(n)
        for n in (10, 11, 12, 13)  # no deferred label: only rows count
    }
    out = gh._parse_deferred_backlog(
        [f"intro\n{_row(10)}\n{_row(11)}\n", f"## table\n{_row(12)}\n"], issues
    )
    assert [x["number"] for x in out] == [10, 11, 12]


def test_backlog_keeps_labelled_issues_and_skips_closed_and_trackers() -> None:
    """Counting rules of an issue counted before are unchanged."""
    issues = {
        1: _issue(1, BUG),
        2: _issue(2, ("deferred", "enhancement", "parity-pending")),
        3: _issue(3, BUG, state="closed"),
        4: _issue(4, (*BUG, "tracking")),
        5: _issue(5, (*BUG, "deferred-scope")),
        6: _issue(6, (*BUG, "needs-confirmation")),
    }
    out = gh._parse_deferred_backlog([""], issues)
    assert [x["number"] for x in out] == [1, 2, 6]
    by = {x["number"]: x for x in out}
    assert by[1]["kind"] == "upstream-bug" and not by[1]["parity_pending"]
    assert by[2]["kind"] == "enhancement" and by[2]["parity_pending"]
    assert by[6]["needs_confirmation"]


def test_parse_169_backlog_wrapper_matches_the_union_of_one_body() -> None:
    """The single-body entry point is the union over one body."""
    issues = {7: _issue(7), 8: _issue(8, BUG)}
    body = _row(7)
    assert gh._parse_169_backlog(body, issues) == gh._parse_deferred_backlog(
        [body], issues
    )


class _FakeGitHub:
    """Serves the endpoints the collector reads."""

    def __init__(self, children: list[dict[str, Any]], issues: list[Any]):
        self.children = children
        self.issues = issues
        self.calls: list[str] = []

    def __call__(self, endpoint: str) -> tuple[Any, str | None]:
        self.calls.append(endpoint)
        if endpoint.endswith("/issues/140"):
            return _issue(140, ("tracking",), body="## Work packages\n"), None
        if "/issues/727/sub_issues" in endpoint:
            prefix, page_s = endpoint.rsplit("page=", 1)
            page = int(page_s)
            batch = self.children[(page - 1) * 100 : page * 100]
            next_ep = (
                f"{prefix}page={page + 1}"
                if page * 100 < len(self.children)
                else None
            )
            return batch, next_ep
        if "/issues?state=all" in endpoint:
            prefix, page_s = endpoint.rsplit("page=", 1)
            page = int(page_s)
            batch = self.issues[(page - 1) * 100 : page * 100]
            next_ep = (
                f"{prefix}page={page + 1}"
                if page * 100 < len(self.issues)
                else None
            )
            return batch, next_ep
        raise AssertionError(endpoint)


def test_sync_reads_register_bodies_of_all_727_children(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The snapshot's deferred list is the union over #169 and #728."""
    fake = _FakeGitHub(
        children=[
            _issue(169, ("tracking",), body=_row(20)),
            _issue(728, ("tracking",), body=_row(21)),
        ],
        issues=[_issue(n) for n in (20, 21, 22)]
        + [
            {**_issue(30), "pull_request": {}, "draft": True},
        ],
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    snap = tmp_path / "s" / "github_snapshot.json"
    payload = gh.sync_github_snapshot(snap)
    assert [x["number"] for x in payload["deferred_169"]] == [20, 21]
    assert payload["backlog_issue"] == 169 and payload["tracker_issue"] == 140
    assert payload["open_pull_requests"] == [
        {"number": 30, "title": "issue 30", "draft": True}
    ]
    assert json.loads(snap.read_text(encoding="utf-8")) == payload
    assert any("/issues/727/sub_issues" in c for c in fake.calls)
    assert not any(c.endswith("/issues/169") for c in fake.calls)


def test_sub_issues_pages_past_one_hundred_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Children are read page by page until a short page."""
    kids = [_issue(1000 + i) for i in range(130)]
    fake = _FakeGitHub(children=kids, issues=[])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    assert len(gh._sub_issues("o/r", 727)) == 130
    assert len([c for c in fake.calls if "sub_issues" in c]) == 2


def test_a_child_without_a_body_contributes_no_rows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A null body (GitHub returns ``None``) is an empty register."""
    child = _issue(728, ("tracking",))
    child["body"] = None
    fake = _FakeGitHub(children=[child], issues=[_issue(5, BUG)])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(tmp_path / "s.json")
    assert [x["number"] for x in payload["deferred_169"]] == [5]


def test_parse_next_link_extracts_relative_rel_next() -> None:
    """RFC 8288 Link header parser extracts only rel='next' relative path."""
    header = (
        "<https://api.github.com/repositories/123/issues?state=all&page=1>; "
        'rel="prev", '
        "<https://api.github.com/repositories/123/issues?state=all&page=3>; "
        'rel="next", '
        "<https://api.github.com/repositories/123/issues?state=all&page=11>; "
        'rel="last"'
    )
    assert gh._parse_next_link(header) == (
        "repositories/123/issues?state=all&page=3"
    )
    last_only = (
        '<https://api.github.com/repos/o/r/issues?page=1>; rel="prev", '
        '<https://api.github.com/repos/o/r/issues?page=1>; rel="first"'
    )
    assert gh._parse_next_link(last_only) is None
    assert gh._parse_next_link(None) is None


def test_gh_api_paged_follows_rel_next_across_short_intermediate_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short pages must not stop pagination when rel='next' link remains."""
    responses = {
        "repos/o/r/issues?state=all&per_page=100&page=1": (
            [_issue(i) for i in range(99)],
            "repositories/123/issues?state=all&per_page=100&page=2",
        ),
        "repositories/123/issues?state=all&per_page=100&page=2": (
            [_issue(i) for i in range(99, 114)],
            None,
        ),
    }

    def fake_with_next(endpoint: str) -> tuple[Any, str | None]:
        return responses[endpoint]

    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake_with_next)
    items = gh._gh_api_paged("repos/o/r/issues?state=all")
    assert len(items) == 114


def test_gh_api_paged_errors_on_empty_page_with_rel_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty response while rel='next' remains must fail loudly."""

    def fake_with_next(endpoint: str) -> tuple[Any, str | None]:
        del endpoint
        return [], "repos/o/r/issues?state=all&per_page=100&page=2"

    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake_with_next)
    with pytest.raises(RuntimeError, match="rel='next'"):
        gh._gh_api_paged("repos/o/r/issues?state=all")


def test_sync_github_snapshot_fails_when_known_gaps_issue_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject truncated snapshots missing issues cited by known_gaps.toml."""
    toml_path = tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    toml_path.parent.mkdir(parents=True)
    toml_path.write_text(
        '[[gaps]]\nsuite = "star"\ncase = "x"\nissue = "#286"\n'
        'cluster_issue = "#994"\n',
        encoding="utf-8",
    )
    snap = tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json"
    fake = _FakeGitHub(children=[], issues=[_issue(524, BUG)])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    with pytest.raises(RuntimeError, match="286"):
        gh.sync_github_snapshot(snap)
    assert not snap.exists()

    # Issue present but cluster_issue absent must also fail loudly.
    fake_missing_cluster = _FakeGitHub(
        children=[], issues=[_issue(286, BUG), _issue(524, BUG)]
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake_missing_cluster)
    with pytest.raises(RuntimeError, match="994"):
        gh.sync_github_snapshot(snap)
    assert not snap.exists()


def test_sync_populates_parity_726_without_extra_api_calls(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sync stores #726/#722/#546 and [Parity]/parity issue states offline."""
    fake = _FakeGitHub(
        children=[],
        issues=[
            _issue(546, ("tracking",)),
            _issue(722, ("tracking", "parity")),
            _issue(726, ("tracking",)),
            {**_issue(781, ("parity",)), "title": "[Parity] Rot boost"},
            {**_issue(880), "title": "[Parity] Auto-diff"},
            _issue(999, state="open"),
        ],
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(tmp_path / "snap.json")
    assert [x["number"] for x in payload["parity_726"]] == [
        546,
        722,
        726,
        781,
        880,
    ]
    by_num = {x["number"]: x for x in payload["parity_726"]}
    assert by_num[722]["labels"] == ["parity", "tracking"]
    assert by_num[781]["labels"] == ["parity"]
    assert by_num[880]["labels"] == []
    assert not any("/issues/726" in c for c in fake.calls)


def test_sync_records_state_of_every_issue_cited_by_known_gaps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cited issue outside every tracker still gets a snapshot record."""
    toml_path = tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    toml_path.parent.mkdir(parents=True)
    toml_path.write_text(
        '[[gaps]]\nsuite = "star"\ncase = "x"\nissue = "#1508"\n'
        'cluster_issue = "#994"\n',
        encoding="utf-8",
    )
    snap = tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json"
    fake = _FakeGitHub(
        children=[],
        issues=[_issue(1508, state="OPEN"), _issue(994, state="closed")],
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(snap)
    assert [
        (x["number"], x["state"]) for x in payload["known_gaps_issues"]
    ] == [(994, "closed"), (1508, "open")]
    assert json.loads(snap.read_text(encoding="utf-8")) == payload


def test_snapshot_without_known_gaps_ledger_records_no_extra_issues(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside the repository layout the list is empty, not an error."""
    fake = _FakeGitHub(children=[], issues=[_issue(5, BUG)])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(tmp_path / "s.json")
    assert payload["known_gaps_issues"] == []


def _ledger_repo(root: pathlib.Path) -> pathlib.Path:
    """A repository tree whose two ledgers cite #153 and #77 (no tracker)."""
    (root / "benchmarks" / "history_harness").mkdir(parents=True)
    (root / "benchmarks" / "module_hex").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "benchmarks" / "history_harness" / "known_gaps.toml").write_text(
        '[[test_gaps]]\nkind = "python_xfail"\nfile = "tests/t.py"\n'
        'test_name = "test_a"\nissue = "#153"\nrole = "physics_gap"\n'
        'expect_fail_when_run = true\nreason = "gap"\n',
        encoding="utf-8",
    )
    (root / "tests" / "t.py").write_text(
        "import pytest\n\n"
        '@pytest.mark.xfail(strict=True, reason="gap (#153)")\n'
        "def test_a() -> None:\n    assert False\n",
        encoding="utf-8",
    )
    (root / "benchmarks" / "module_hex" / "known_module_gaps.toml").write_text(
        '[[gaps]]\nmodule = "m"\nstatus = "nonzero_ulp"\nissue = "#77"\n',
        encoding="utf-8",
    )
    return root


def test_sync_extracts_unported_branches_declaration_issues(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issues in ``unported_branches_declarations.toml`` enter snapshot."""
    decl = (
        tmp_path
        / "benchmarks"
        / "dashboard"
        / "unported_branches_declarations.toml"
    )
    decl.parent.mkdir(parents=True)
    decl.write_text(
        'schema_version = 1\n[[entries]]\nid = "demo"\nissue = "#804"\n'
        '[[entries]]\nid = "demo2"\nissue = "#1794"\n',
        encoding="utf-8",
    )
    snap = tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json"
    fake = _FakeGitHub(
        children=[],
        issues=[_issue(804, state="OPEN"), _issue(1794, state="OPEN")],
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(snap)
    assert [
        (x["number"], x["state"]) for x in payload["known_gaps_issues"]
    ] == [(804, "open"), (1794, "open")]


@pytest.mark.parametrize("state", ["open", "closed"])
def test_producer_output_through_the_known_gaps_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """The gate reads what `sync_github_snapshot` wrote, open and closed."""
    repo = _ledger_repo(tmp_path)
    snap = repo / "benchmarks" / "dashboard" / "github_snapshot.json"
    fake = _FakeGitHub(
        children=[],
        issues=[_issue(153, state=state), _issue(77, state=state)],
    )
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(snap)
    assert [
        (x["number"], x["state"]) for x in payload["known_gaps_issues"]
    ] == [
        (77, state),
        (153, state),
    ]
    res = known_gaps_gate.verify_known_gaps_gate(repo)
    assert res.ok is (state == "open")
    if state == "closed":
        assert len(res.closed_issue_violations) == 1


def test_sync_rejects_an_issue_without_a_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing `state` is an error, never recorded as open."""
    repo = _ledger_repo(tmp_path)
    broken = _issue(153)
    del broken["state"]
    fake = _FakeGitHub(children=[], issues=[broken, _issue(77)])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    with pytest.raises(KeyError, match="state"):
        gh.sync_github_snapshot(
            repo / "benchmarks" / "dashboard" / "github_snapshot.json"
        )


def test_sync_retains_issue_140_from_direct_fetch_when_missing_from_pages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct `#140` fetch seeds the map even if paged `/issues` omits it."""
    toml_path = tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    toml_path.parent.mkdir(parents=True)
    toml_path.write_text(
        '[[gaps]]\nsuite = "star"\ncase = "x"\nissue = "#140"\n',
        encoding="utf-8",
    )
    snap = tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json"
    fake = _FakeGitHub(children=[], issues=[])
    monkeypatch.setattr(gh, "_gh_api_json_with_next", fake)
    payload = gh.sync_github_snapshot(snap)
    assert [
        (x["number"], x["state"]) for x in payload["known_gaps_issues"]
    ] == [(140, "open")]
    assert any("sort=created&direction=asc" in call for call in fake.calls)
