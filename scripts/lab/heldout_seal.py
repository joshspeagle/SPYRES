# SPDX-License-Identifier: GPL-3.0-or-later
"""Stratified held-out draw and its SHA-256 seal (#2213).

The held-out case list is private. The repository holds only a seal: the
SHA-256 of a canonical plaintext made of a schema line, a random 32-byte
salt and the sorted case ids. The salt also keys the draw, so the
selection rule can be public while the selected cases stay unknown to
anyone without the private plaintext.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

SEAL_SCHEMA = "spyres-heldout-seal/1"
PLAINTEXT_SCHEMA = "spyres-heldout/1"


def draw_rank(salt: bytes, case_id: str) -> str:
    """Return the secret ranking key of a case for the held-out draw.

    Args:
        salt: Secret 32-byte salt.
        case_id: ``suite/case`` identifier.

    Returns:
        Hex SHA-256 of ``salt || 0x00 || case_id``.
    """
    return hashlib.sha256(salt + b"\x00" + case_id.encode()).hexdigest()


def draw_heldout(
    salt: bytes,
    pool: Mapping[str, str],
    quotas: Mapping[str, int],
) -> dict[str, str]:
    """Draw a stratified held-out set.

    Within each stratum, pool cases are ranked by :func:`draw_rank` and the
    first ``quotas[stratum]`` are taken.

    Args:
        salt: Secret 32-byte salt.
        pool: Stratum label keyed by eligible case id.
        quotas: Number of cases to draw per stratum.

    Returns:
        Stratum label keyed by drawn case id, sorted by case id.

    Raises:
        ValueError: If a stratum has fewer pool cases than its quota.
    """
    drawn: dict[str, str] = {}
    for stratum in sorted(quotas):
        members = sorted(c for c, s in pool.items() if s == stratum)
        k = quotas[stratum]
        if k > len(members):
            raise ValueError(
                f"stratum {stratum}: quota {k} exceeds pool {len(members)}"
            )
        ranked = sorted(members, key=lambda c: draw_rank(salt, c))
        for c in ranked[:k]:
            drawn[c] = stratum
    return dict(sorted(drawn.items()))


def canonical_plaintext(salt: bytes, cases: Iterable[str]) -> bytes:
    """Return the canonical byte string that the seal hashes.

    Args:
        salt: Secret 32-byte salt.
        cases: Held-out case ids (sorted and de-duplicated here).

    Returns:
        ``schema line, salt hex line, one case per line``, UTF-8 encoded.
    """
    lines = [PLAINTEXT_SCHEMA, f"salt={salt.hex()}", *sorted(set(cases))]
    return ("\n".join(lines) + "\n").encode()


def seal_hash(salt: bytes, cases: Iterable[str]) -> str:
    """Return the SHA-256 seal of a held-out set.

    Args:
        salt: Secret 32-byte salt.
        cases: Held-out case ids.

    Returns:
        Hex digest of :func:`canonical_plaintext`.
    """
    return hashlib.sha256(canonical_plaintext(salt, cases)).hexdigest()


def proportional_quotas(
    pools: Mapping[str, int], total: int, zero: Iterable[str] = ()
) -> dict[str, int]:
    """Split ``total`` draws across strata in proportion to their pools.

    Every non-empty stratum not listed in ``zero`` gets at least one draw
    and never more than its pool. Starting from ``max(1, floor(share))``,
    draws are added to the stratum furthest below its proportional share
    (or removed from the one furthest above it) until they sum to
    ``total``; ties go to the first stratum label in sort order.

    Args:
        pools: Pool size keyed by stratum label.
        total: Number of cases to draw.
        zero: Strata that must get no draw.

    Returns:
        Quota keyed by stratum label, for the eligible strata only.

    Raises:
        ValueError: If ``total`` is below the number of eligible strata or
            above their combined pool.
    """
    skip = set(zero)
    elig = {s: n for s, n in sorted(pools.items()) if n > 0 and s not in skip}
    size = sum(elig.values())
    if not len(elig) <= total <= size:
        raise ValueError(f"cannot draw {total} from strata {elig}")
    share = {s: total * n / size for s, n in elig.items()}
    q = {s: min(elig[s], max(1, int(share[s]))) for s in elig}
    while sum(q.values()) < total:
        s = max(
            (s for s in elig if q[s] < elig[s]),
            key=lambda s: (share[s] - q[s], [-ord(ch) for ch in s]),
        )
        q[s] += 1
    while sum(q.values()) > total:
        s = min(
            (s for s in elig if q[s] > 1),
            key=lambda s: (share[s] - q[s], s),
        )
        q[s] -= 1
    return q
