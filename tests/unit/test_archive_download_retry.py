# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline tests for archive download retries and resume (`#1930`)."""

from __future__ import annotations

import io
import pathlib
import urllib.request
from collections.abc import Callable

import pytest

from spyres.data import _archive

_PAYLOAD = b"0123456789"
_URL = "https://example.org/bundle.bin"


class _FakeResp:
    """Minimal ``urlopen`` response that can fail after some bytes."""

    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_range: str | None = None,
        fail_after: int | None = None,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers: dict[str, str] = {}
        if content_range is not None:
            self.headers["Content-Range"] = content_range
        self._fail_after = fail_after

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, n: int) -> bytes:
        if self._fail_after is not None:
            if self._buf.tell() >= self._fail_after:
                raise BrokenPipeError(32, "Broken pipe")
            n = min(n, self._fail_after - self._buf.tell())
        return self._buf.read(n)


def _install_fake_urlopen(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[Callable[[urllib.request.Request], _FakeResp]],
) -> list[str | None]:
    """Serve ``responses`` in order and record each request\x27s Range."""
    seen_ranges: list[str | None] = []

    def fake_urlopen(req: urllib.request.Request, timeout: int) -> _FakeResp:
        seen_ranges.append(req.get_header("Range"))
        return responses[len(seen_ranges) - 1](req)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return seen_ranges


def test_download_resumes_from_partial_file_on_206(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-stream failure resumes with a Range request answered by 206."""
    seen = _install_fake_urlopen(
        monkeypatch,
        [
            lambda _req: _FakeResp(_PAYLOAD, fail_after=4),
            lambda _req: _FakeResp(
                _PAYLOAD[4:], status=206, content_range="bytes 4-9/10"
            ),
        ],
    )
    dst = tmp_path / "dl" / "bundle.bin"
    _archive._download_archive(_URL, dst, len(_PAYLOAD), backoff_sec=0.0)
    assert (dst.read_bytes(), seen) == (_PAYLOAD, [None, "bytes=4-"])


def test_download_restarts_from_zero_when_server_answers_200(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 200 answer to a Range request rewrites the file from byte zero."""
    _install_fake_urlopen(
        monkeypatch,
        [
            lambda _req: _FakeResp(_PAYLOAD, fail_after=4),
            lambda _req: _FakeResp(_PAYLOAD, status=200),
        ],
    )
    dst = tmp_path / "dl" / "bundle.bin"
    _archive._download_archive(_URL, dst, len(_PAYLOAD), backoff_sec=0.0)
    assert dst.read_bytes() == _PAYLOAD


def test_download_raises_and_cleans_up_when_retries_are_exhausted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every attempt failing raises RuntimeError and leaves no .part file."""
    _install_fake_urlopen(
        monkeypatch,
        [lambda _req: _FakeResp(_PAYLOAD, fail_after=4)] * 3,
    )
    dst = tmp_path / "dl" / "bundle.bin"
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        _archive._download_archive(
            _URL, dst, len(_PAYLOAD), attempts=3, backoff_sec=0.0
        )
    assert list((tmp_path / "dl").iterdir()) == []


def test_download_with_short_body_after_retry_raises_size_mismatch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retried download that ends short still fails the size check."""
    _install_fake_urlopen(
        monkeypatch,
        [
            lambda _req: _FakeResp(_PAYLOAD, fail_after=4),
            lambda _req: _FakeResp(_PAYLOAD[:7], status=200),
        ],
    )
    dst = tmp_path / "dl" / "bundle.bin"
    with pytest.raises(ValueError, match="Downloaded size mismatch"):
        _archive._download_archive(_URL, dst, len(_PAYLOAD), backoff_sec=0.0)
