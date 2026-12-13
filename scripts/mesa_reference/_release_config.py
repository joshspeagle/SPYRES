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
) -> fetch.UpstreamReleaseConfig:
    """Load canonical release config from ``bundles.toml`` with overrides.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` file.
        mesa_release: Optional bare MESA release override (e.g. ``26.4.1``).
        sdk_version: Optional MESA SDK version override.
        bundle_tag: Optional GitHub release tag override (e.g. ``data-v1``).

    Returns:
        Resolved ``UpstreamReleaseConfig`` instance.
    """
    return fetch.load_release_config(
        manifest_path,
        mesa_release=mesa_release,
        sdk_version=sdk_version,
        bundle_tag=bundle_tag,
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
