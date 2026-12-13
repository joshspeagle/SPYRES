# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared canonical MESA release config helper for reference capture scripts.

Reads ``src/spyres/data/bundles.toml`` via :mod:`spyres.data.fetch` as the
single source of truth for the pinned MESA release, MESA SDK version, and
GitHub data release tag while allowing uniform CLI and environment overrides.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
_SRC_DIR: str = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from spyres.data import fetch  # noqa: E402


def load_config(
    manifest_path: pathlib.Path | None = None,
    *,
    mesa_release: str | None = None,
    sdk_version: str | None = None,
    bundle_tag: str | None = None,
    name: str | None = None,
    version_number: str | None = None,
    git_tag: str | None = None,
    git_commit: str | None = None,
    release_date: str | None = None,
    zenodo_record: str | None = None,
    zenodo_doi: str | None = None,
    archive: str | None = None,
    archive_md5: str | None = None,
    sdk_zenodo_record: str | None = None,
    compiler: str | None = None,
    math_backend: str | None = None,
) -> fetch.UpstreamReleaseConfig:
    """Load canonical release config from ``bundles.toml`` with overrides.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` file.
        mesa_release: Optional bare MESA release override (e.g. ``26.4.1``).
        sdk_version: Optional MESA SDK version override.
        bundle_tag: Optional GitHub release tag override (e.g. ``data-v1``).
        name: Optional human-readable release name override.
        version_number: Optional MESA ``version_number`` override.
        git_tag: Optional upstream MESA git tag override.
        git_commit: Optional upstream MESA git commit SHA override.
        release_date: Optional upstream release date (``YYYY-MM-DD``).
        zenodo_record: Optional upstream MESA Zenodo record ID.
        zenodo_doi: Optional upstream MESA Zenodo DOI string.
        archive: Optional upstream MESA archive filename.
        archive_md5: Optional upstream MESA archive MD5 checksum.
        sdk_zenodo_record: Optional MESA SDK Zenodo record ID.
        compiler: Optional Fortran compiler string.
        math_backend: Optional math backend identifier.

    Returns:
        Resolved ``UpstreamReleaseConfig`` instance.
    """
    return fetch.load_release_config(
        manifest_path,
        mesa_release=mesa_release,
        sdk_version=sdk_version,
        bundle_tag=bundle_tag,
        name=name,
        version_number=version_number,
        git_tag=git_tag,
        git_commit=git_commit,
        release_date=release_date,
        zenodo_record=zenodo_record,
        zenodo_doi=zenodo_doi,
        archive=archive,
        archive_md5=archive_md5,
        sdk_zenodo_record=sdk_zenodo_record,
        compiler=compiler,
        math_backend=math_backend,
    )


def add_release_args(
    parser: argparse.ArgumentParser,
    *,
    manifest_flag: str = "--bundles-manifest",
) -> None:
    """Register standard release-config override flags on ``parser``.

    Args:
        parser: Argument parser to mutate in place.
        manifest_flag: CLI flag name for overriding ``bundles.toml``.
    """
    parser.add_argument(
        manifest_flag,
        dest="bundles_manifest",
        type=pathlib.Path,
        default=None,
        help="Path to bundles.toml manifest (default: repo manifest).",
    )
    parser.add_argument(
        "--mesa-release",
        default=None,
        help="Override upstream MESA release (default from bundles.toml).",
    )
    parser.add_argument(
        "--sdk-version",
        default=None,
        help="Override MESA SDK version string (default from bundles.toml).",
    )
    parser.add_argument(
        "--bundle-tag",
        default=None,
        help="Override GitHub release tag (default from bundles.toml).",
    )


def config_from_args(args: argparse.Namespace) -> fetch.UpstreamReleaseConfig:
    """Resolve ``UpstreamReleaseConfig`` from parsed CLI ``args``.

    Args:
        args: Parsed namespace populated via :func:`add_release_args`.

    Returns:
        Resolved ``UpstreamReleaseConfig`` instance.
    """
    manifest = getattr(args, "bundles_manifest", None)
    return load_config(
        manifest.resolve() if manifest is not None else None,
        mesa_release=getattr(args, "mesa_release", None),
        sdk_version=getattr(args, "sdk_version", None),
        bundle_tag=getattr(args, "bundle_tag", None),
    )


def default_ground_truth_root(cfg: fetch.UpstreamReleaseConfig) -> pathlib.Path:
    """Return default ``MESA_GROUND_TRUTH_ROOT`` path for ``cfg``.

    Args:
        cfg: Resolved release configuration.

    Returns:
        Path from ``MESA_GROUND_TRUTH_ROOT`` or home-directory default.
    """
    raw = os.environ.get("MESA_GROUND_TRUTH_ROOT")
    if raw:
        return pathlib.Path(raw)
    return pathlib.Path.home() / cfg.default_ground_truth_dirname


def default_mesa_dir(cfg: fetch.UpstreamReleaseConfig) -> pathlib.Path:
    """Return default ``MESA_DIR`` path for ``cfg``.

    Args:
        cfg: Resolved release configuration.

    Returns:
        Path from ``MESA_DIR`` or home-directory default.
    """
    raw = os.environ.get("MESA_DIR")
    if raw:
        return pathlib.Path(raw)
    return pathlib.Path.home() / cfg.default_mesa_dirname


def default_mesasdk_root(cfg: fetch.UpstreamReleaseConfig) -> pathlib.Path:
    """Return default ``MESASDK_ROOT`` path for ``cfg``.

    Args:
        cfg: Resolved release configuration.

    Returns:
        Path from ``MESASDK_ROOT`` or home-directory default.
    """
    raw = os.environ.get("MESASDK_ROOT")
    if raw:
        return pathlib.Path(raw)
    return pathlib.Path.home() / cfg.default_mesasdk_dirname
