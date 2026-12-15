# SPDX-License-Identifier: GPL-3.0-or-later
"""GitHub tracker and pull-request snapshot collector (`#174`).

Reads `#140` for the work phases, the deferred register tables of every
child tracker of the Deferred super-tracker `#727`, and the open pull
requests.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tomllib
import urllib.request
from collections.abc import Sequence
from typing import Any

#: GitHub caps a parent issue at 100 sub-issues, so the trackers sit under
#: super-trackers: `#725` Work (holds `#140`), `#726` Parity (`#546`, `#722`)
#: and `#727` Deferred (`#169`, `#728`). The collector reads the deferred
#: register from every child tracker of `#727`, so a new continuation tracker
#: needs no code change. `#725` and `#726` are named for reference: `#140`'s
#: phases are parsed as before, and this collector counts no `[Parity]` issue.
WORK_SUPER_TRACKER = 725
PARITY_SUPER_TRACKER = 726
DEFERRED_SUPER_TRACKER = 727

_PHASE_ORDER: tuple[str, ...] = (
    "Phase 0",
    "Phase A",
    "Phase B",
    "Phase C",
    "Phase D",
    "Phase E",
    "Deferred scope",
)


_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;[^,]*\brel="next"')
_API_ORIGIN = "https://api.github.com/"


def _parse_next_link(link_header: str | None) -> str | None:
    """Return the relative GitHub API endpoint for ``rel="next"``, if any."""
    if not link_header:
        return None
    for part in re.split(r",\s*(?=<)", link_header.strip()):
        match = _LINK_NEXT_RE.search(part)
        if match is None:
            continue
        url = match.group(1).strip()
        if url.startswith(_API_ORIGIN):
            return url[len(_API_ORIGIN) :]
        return url.lstrip("/")
    return None


def _split_gh_headers_and_body(raw: str) -> tuple[str | None, str]:
    """Extract the final HTTP ``Link`` header and body from ``gh -i``."""
    text = raw.replace("\r\n", "\n")
    link_header: str | None = None
    while "\n\n" in text:
        head, _, rest = text.partition("\n\n")
        if not head.lstrip().startswith("HTTP/"):
            break
        for line in head.splitlines():
            if line.lower().startswith("link:"):
                link_header = line.split(":", 1)[1].strip()
        text = rest
        if not rest.lstrip().startswith("HTTP/"):
            break
    return link_header, text


def _gh_api_json_with_next(endpoint: str) -> tuple[Any, str | None]:
    """Fetch JSON and ``rel="next"`` cursor via ``GITHUB_TOKEN`` or ``gh``."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        url = f"{_API_ORIGIN}{endpoint.lstrip('/')}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "spyres-dashboard",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            next_ep = _parse_next_link(resp.headers.get("Link"))
            return payload, next_ep
    proc = subprocess.run(
        ["gh", "api", "-i", endpoint],
        check=True,
        capture_output=True,
        text=True,
    )
    link_header, body = _split_gh_headers_and_body(proc.stdout)
    return json.loads(body), _parse_next_link(link_header)


def _gh_api_json(endpoint: str) -> Any:
    """Fetch JSON from GitHub REST API via ``GITHUB_TOKEN`` or ``gh api``."""
    payload, _ = _gh_api_json_with_next(endpoint)
    return payload


def _gh_api_paged(
    endpoint_prefix: str, *, per_page: int = 100
) -> list[dict[str, Any]]:
    """Fetch all pages of a GitHub list endpoint via ``Link`` pagination."""
    sep = "&" if "?" in endpoint_prefix else "?"
    out: list[dict[str, Any]] = []
    next_endpoint: str | None = (
        f"{endpoint_prefix}{sep}per_page={per_page}&page=1"
    )
    seen: set[str] = set()
    while next_endpoint is not None:
        if next_endpoint in seen:
            raise RuntimeError(
                f"GitHub pagination loop detected at {next_endpoint}"
            )
        seen.add(next_endpoint)
        batch, following = _gh_api_json_with_next(next_endpoint)
        if not isinstance(batch, list):
            raise RuntimeError(
                f"Expected list page from {next_endpoint}, "
                f"got {type(batch).__name__}"
            )
        if not batch:
            if following is not None:
                raise RuntimeError(
                    f"Empty page returned from {next_endpoint} "
                    "while rel='next' link remained"
                )
            break
        out.extend(batch)
        next_endpoint = following
    return out


def _parse_140_phases(
    body_140: str, issues_by_num: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Group `#140` sub-issues by phase and append `deferred-scope` issues."""
    phase_issues: dict[str, list[int]] = {p: [] for p in _PHASE_ORDER}
    current_phase: str | None = None
    in_work_packages = False
    for line in body_140.splitlines():
        if line.startswith("## Work packages"):
            in_work_packages = True
            continue
        if in_work_packages and line.startswith("## "):
            break
        if not in_work_packages:
            continue
        if line.startswith("### "):
            header = line[4:].strip()
            current_phase = next(
                (p for p in _PHASE_ORDER[:6] if header.startswith(p)), None
            )
            continue
        if current_phase is not None and line.lstrip().startswith("- ["):
            m = re.search(r"#(\d+)\b", line)
            if m is not None:
                inum = int(m.group(1))
                if inum not in phase_issues[current_phase]:
                    phase_issues[current_phase].append(inum)

    seen_140: set[int] = set()
    for nums in phase_issues.values():
        seen_140.update(nums)
    for num, item in sorted(issues_by_num.items()):
        labels = {str(lb["name"]) for lb in item.get("labels", [])}
        if "deferred-scope" in labels and num not in seen_140:
            phase_issues["Deferred scope"].append(num)
            seen_140.add(num)

    phases_payload: list[dict[str, Any]] = []
    for pname in _PHASE_ORDER:
        items_out = [
            {
                "number": inum,
                "title": str(issues_by_num[inum]["title"]),
                "state": str(issues_by_num[inum]["state"]),
            }
            for inum in sorted(phase_issues[pname])
            if inum in issues_by_num
        ]
        phases_payload.append(
            {
                "phase": pname,
                "open": sum(1 for x in items_out if x["state"] == "open"),
                "closed": sum(1 for x in items_out if x["state"] == "closed"),
                "issues": items_out,
            }
        )
    return phases_payload


def _parse_deferred_backlog(
    bodies: Sequence[str], issues_by_num: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Extract open deferred backlog issues from the register tables.

    Args:
        bodies: Bodies of the child trackers of `#727`; a table row that
            starts with ``| #<n>`` registers issue ``n``. Rows are unioned.
        issues_by_num: All repository issues by number.

    Returns:
        Open backlog issues: those a register row names, plus those labelled
        ``deferred`` with ``upstream-bug`` or ``enhancement``.
    """
    nums_in_169 = {
        int(m.group(1))
        for body in bodies
        for line in body.splitlines()
        if line.startswith("| #") and (m := re.match(r"^\|\s*#(\d+)\b", line))
    }
    deferred_items: list[dict[str, Any]] = []
    for num, item in sorted(issues_by_num.items()):
        if str(item.get("state")) != "open":
            continue
        labels = {str(lb["name"]) for lb in item.get("labels", [])}
        if labels & {"tracking", "deferred-scope"}:
            continue
        is_backlog_label = "deferred" in labels and bool(
            labels & {"upstream-bug", "enhancement"}
        )
        if is_backlog_label or num in nums_in_169:
            kind = "enhancement" if "enhancement" in labels else "upstream-bug"
            deferred_items.append(
                {
                    "number": num,
                    "title": str(item["title"]),
                    "state": str(item["state"]),
                    "kind": kind,
                    "parity_pending": "parity-pending" in labels,
                    "needs_confirmation": "needs-confirmation" in labels,
                }
            )
    return deferred_items


def _parse_169_backlog(
    body_169: str, issues_by_num: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Extract open deferred backlog issues from one register body."""
    return _parse_deferred_backlog([body_169], issues_by_num)


def _sub_issues(repo: str, parent: int) -> list[dict[str, Any]]:
    """List the sub-issues of ``parent`` (GitHub's sub-issues API, paged)."""
    return _gh_api_paged(f"repos/{repo}/issues/{parent}/sub_issues")


def _known_gaps_issue_numbers(
    snapshot_path: pathlib.Path,
) -> set[int]:
    """Issues cited by the gap ledgers next to a repository snapshot.

    The ledgers are ``history_harness/known_gaps.toml`` (``issue`` and
    ``cluster_issue`` of ``[[gaps]]``, ``issue`` of ``[[test_gaps]]``),
    ``module_hex/known_module_gaps.toml`` (``issue`` of ``[[gaps]]``), and
    ``dashboard/unported_branches_declarations.toml`` (``issue`` of
    ``[[entries]]``), the files whose gates read issue states from the snapshot.

    Returns:
        The ``#N`` numbers the ledgers cite (empty when the snapshot is not
        under ``benchmarks/dashboard/`` or no ledger is present).
    """
    if (
        snapshot_path.parent.name != "dashboard"
        or snapshot_path.parent.parent.name != "benchmarks"
    ):
        return set()
    bench = snapshot_path.parent.parent
    ledgers = (
        (
            bench / "history_harness" / "known_gaps.toml",
            ("gaps", "test_gaps"),
            ("issue", "cluster_issue"),
        ),
        (
            bench / "module_hex" / "known_module_gaps.toml",
            ("gaps",),
            ("issue",),
        ),
        (
            bench / "dashboard" / "unported_branches_declarations.toml",
            ("entries",),
            ("issue",),
        ),
    )
    referenced: set[int] = set()
    for toml_path, sections, fields in ledgers:
        if not toml_path.is_file():
            continue
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        for section in sections:
            for item in raw.get(section, []):
                if not isinstance(item, dict):
                    continue
                for field in fields:
                    match = re.search(
                        r"#([1-9][0-9]*)\b", str(item.get(field, ""))
                    )
                    if match is not None:
                        referenced.add(int(match.group(1)))
    return referenced


def _known_gaps_issues(
    snapshot_path: pathlib.Path, issues_by_num: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """State of every issue cited by the gap ledgers.

    The gate resolves issue states from the snapshot alone, and the other
    snapshot lists hold only issues of ``#140``, the deferred registers and
    the parity issues, so a citation of any other issue (a bug filed under
    its own tracker) needs its own record.

    Raises:
        RuntimeError: If a cited issue does not exist on GitHub.
    """
    referenced = _known_gaps_issue_numbers(snapshot_path)
    missing = sorted(num for num in referenced if num not in issues_by_num)
    if missing:
        raise RuntimeError(
            "GitHub snapshot missing issue(s) referenced by "
            f"the gap ledgers: {missing}"
        )
    return [
        {
            "number": num,
            "title": str(issues_by_num[num].get("title", "")),
            "state": str(issues_by_num[num]["state"]).lower(),
        }
        for num in sorted(referenced)
    ]


def _parse_parity_issues(
    issues_by_num: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract ``#726`` parity trackers and ``[Parity]`` issue states."""
    items: list[dict[str, Any]] = []
    for num, item in sorted(issues_by_num.items()):
        title = str(item.get("title", ""))
        labels = {str(lb["name"]) for lb in item.get("labels", [])}
        if (
            num in (546, 722, 726)
            or title.startswith("[Parity]")
            or "parity" in labels
        ):
            items.append(
                {
                    "number": num,
                    "title": title,
                    "state": str(item["state"]).lower(),
                    "labels": sorted(labels),
                }
            )
    return items


def sync_github_snapshot(
    snapshot_path: pathlib.Path, repo: str = "joshspeagle/SPYRES"
) -> dict[str, Any]:
    """Query GitHub API for `#140`, `#726` parity states, `#727`, and open PRs.

    The payload also records ``known_gaps_issues``: the number, title and
    state of every issue the gap ledgers cite (``known_gaps.toml`` and
    ``known_module_gaps.toml``), so a gap may cite an issue that no tracker
    lists. A cited issue missing from GitHub raises. A branch that cites a
    new issue runs this sync and commits the refreshed snapshot.

    The deferred register is the union of the tables in the bodies of every
    child tracker of `#727` (`#169`, `#728`, and later continuations).
    """
    issue_140 = _gh_api_json(f"repos/{repo}/issues/140")
    deferred_trackers = _sub_issues(repo, DEFERRED_SUPER_TRACKER)
    # Sort ascending by creation so concurrent issue/PR creations never shift
    # page boundaries across `per_page=100` calls, and ensure `#140` itself is
    # always seeded from the direct fetch above.
    all_items = _gh_api_paged(
        f"repos/{repo}/issues?state=all&sort=created&direction=asc"
    )

    issues_by_num: dict[int, dict[str, Any]] = {}
    open_prs: list[dict[str, Any]] = []
    for item in all_items:
        num = int(item["number"])
        if "pull_request" in item:
            if item.get("state") == "open":
                open_prs.append(
                    {
                        "number": num,
                        "title": str(item["title"]),
                        "draft": bool(item.get("draft", False)),
                    }
                )
        else:
            issues_by_num[num] = item
    issues_by_num.setdefault(140, issue_140)

    known_gaps_issues = _known_gaps_issues(snapshot_path, issues_by_num)

    payload = {
        "repo": repo,
        "tracker_issue": 140,
        "backlog_issue": 169,
        "phases_140": _parse_140_phases(
            str(issue_140.get("body", "")), issues_by_num
        ),
        "open_pull_requests": sorted(open_prs, key=lambda x: int(x["number"])),
        "deferred_169": _parse_deferred_backlog(
            [str(t.get("body") or "") for t in deferred_trackers],
            issues_by_num,
        ),
        "parity_726": _parse_parity_issues(issues_by_num),
        "known_gaps_issues": known_gaps_issues,
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload
