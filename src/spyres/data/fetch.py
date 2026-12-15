# SPDX-License-Identifier: GPL-3.0-or-later
"""Download, SHA-256-verify, and unpack ``data-v1`` physics and test bundles.

Can run either through the installed ``spyres data`` CLI or directly via
``python3 src/spyres/data/fetch.py`` in clean Rust-only CI jobs prior to
building ``spyres._rust``.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import pathlib
import sys
import tomllib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spyres.data import _archive
elif __package__:
    from spyres.data import _archive
else:
    _data_dir = str(pathlib.Path(__file__).resolve().parent)
    if _data_dir not in sys.path:
        sys.path.insert(0, _data_dir)
    import _archive


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamReference:
    """Machine-readable provenance record for the pinned MESA release."""

    name: str
    version_number: str
    git_tag: str
    git_commit: str
    release_date: str
    zenodo_record: str
    zenodo_doi: str
    archive: str
    archive_md5: str
    sdk_version: str
    sdk_zenodo_record: str
    compiler: str
    math_backend: str

    def summary_line(self) -> str:
        """Return a concise single-line provenance summary."""
        short = self.git_commit[:7]
        return (
            f"{self.name} (tag {self.git_tag}, commit {short}, "
            f"DOI {self.zenodo_doi}, SDK {self.sdk_version}, "
            f"{self.compiler}, {self.math_backend})"
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ReleaseMetadata:
    """GitHub release target metadata parsed from ``[release]``.

    Attributes:
        repo: GitHub ``owner/name`` repository hosting release assets.
        tag: Release tag hosting the data bundles (for example ``data-v1``).
    """

    repo: str
    tag: str


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamReleaseConfig:
    """Canonical upstream MESA release and SPYRES bundle release configuration.

    Attributes:
        upstream: Resolved upstream MESA and SDK provenance record.
        release: GitHub release repository and bundle tag metadata.
    """

    upstream: UpstreamReference
    release: ReleaseMetadata

    @property
    def mesa_release(self) -> str:
        """Normalized bare MESA release string (for example ``26.4.1``)."""
        raw = self.upstream.git_tag or self.upstream.version_number
        return raw.lstrip("r")

    @property
    def mesa_release_slug(self) -> str:
        """Underscore-separated MESA release slug (for example ``26_4_1``)."""
        return self.mesa_release.replace(".", "_")

    @property
    def sdk_short_version(self) -> str:
        """Short MESA SDK version suffix without host-platform prefix."""
        ver = self.upstream.sdk_version
        for prefix in ("x86_64-linux-", "aarch64-linux-", "aarch64-macos-"):
            if ver.startswith(prefix):
                return ver.removeprefix(prefix)
        return ver

    @property
    def default_mesa_dirname(self) -> str:
        """Default unpacked upstream MESA directory basename."""
        archive = self.upstream.archive
        if archive:
            stem = pathlib.Path(archive).stem
            if stem.endswith(".tar"):
                stem = pathlib.Path(stem).stem
            if stem:
                return stem
        return f"mesa-{self.mesa_release}"

    @property
    def default_mesasdk_dirname(self) -> str:
        """Default unpacked MESA SDK directory basename."""
        return f"mesasdk-{self.sdk_short_version}"

    @property
    def default_ground_truth_dirname(self) -> str:
        """Default local MESA ground-truth staging directory basename."""
        return f"mesa-ground-truth-{self.mesa_release}"

    @property
    def sdk_archive_name(self) -> str:
        """Default MESA SDK archive filename for ``sdk_version``."""
        return f"mesasdk-{self.upstream.sdk_version}.tar.gz"


@dataclasses.dataclass(frozen=True, slots=True)
class ReleaseBundle:
    """Metadata and checksum record for one ``data-v1`` release archive."""

    name: str
    archive: str
    kind: str
    target_relpath: str
    archive_sha256: str
    archive_size_bytes: int
    unpacked_sha256: str
    unpacked_size_bytes: int
    test_only: bool
    description: str
    sentinel_relpaths: tuple[str, ...] = ()
    bundle_root: str = "data"
    manifest_file: str = ""
    manifest_dir: str = ""
    on_demand: bool = False
    environment_variable: str = ""
    environment_relpath: str = ""
    source_doi: str = ""
    license: str = ""
    citation: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class EmbeddedIonizationAsset:
    """Provenance and grid metadata for embedded ``ion_tables_full.bin``."""

    name: str
    format: str
    crate_relpath: str
    manifest_relpath: str
    builder_script: str
    make_target: str
    source_dir: str
    source_tarball: str
    file_prefix: str
    z1_suffix: str
    z1_suffix_choices: tuple[str, ...]
    sha256: str
    size_bytes: int
    ion_version: int
    min_version: int
    num_tables: int
    num_vals: int
    num_log_qs: int
    log_q_min: float
    log_q_max: float
    del_log_q: float
    num_log_ts: int
    log_t_min: float
    log_t_max: float
    del_log_t: float
    value_scale: int
    description: str


def is_runtime_cache_disabled() -> bool:
    """Return ``True`` when ``SPYRES_DISABLE_RUNTIME_CACHE`` is enabled."""
    raw = os.environ.get("SPYRES_DISABLE_RUNTIME_CACHE", "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _paths_overlap(a: pathlib.Path, b: pathlib.Path) -> bool:
    """Return ``True`` when resolved paths ``a`` and ``b`` equal or nest."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _resolve_cache_path_unconditional(
    explicit: str | pathlib.Path | None = None,
    *,
    data_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the versioned ``v1`` runtime cache path even when disabled.

    Appends ``v{RUNTIME_CACHE_SCHEMA_VERSION}`` unless the target directory
    already ends with that version segment, and raises ``ValueError`` if the
    resolved cache path overlaps ``resolve_data_dir(data_dir)``.
    """
    ver = f"v{_archive.RUNTIME_CACHE_SCHEMA_VERSION}"
    if explicit is not None:
        base = pathlib.Path(explicit).expanduser()
    elif env_dir := os.environ.get("SPYRES_CACHE_DIR", "").strip():
        base = pathlib.Path(env_dir).expanduser()
    elif xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        base = pathlib.Path(xdg).expanduser() / "spyres" / "derived"
    else:
        base = pathlib.Path.home() / ".cache" / "spyres" / "derived"
    target = base if base.name == ver else base / ver
    c_root = target.resolve()
    d_root = resolve_data_dir(data_dir)
    if _paths_overlap(c_root, d_root):
        msg = (
            f"Runtime cache directory {c_root} overlaps physics data directory "
            f"{d_root}; set SPYRES_CACHE_DIR to a separate path."
        )
        raise ValueError(msg)
    return c_root


def resolve_cache_dir(
    explicit: str | pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Resolve the separate, versioned runtime derived-cache directory.

    Returns ``None`` when ``SPYRES_DISABLE_RUNTIME_CACHE`` is enabled, and
    raises ``ValueError`` if ``SPYRES_CACHE_DIR`` (or ``explicit``) overlaps
    ``resolve_data_dir``.
    """
    if is_runtime_cache_disabled():
        return None
    return _resolve_cache_path_unconditional(explicit)


def resolve_data_dir(
    explicit: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the canonical SPYRES physics table directory.

    Precedence:
    1. ``explicit`` argument if provided.
    2. ``$SPYRES_DATA_DIR`` if set and non-empty.
    3. ``$XDG_CACHE_HOME/spyres/data`` if ``XDG_CACHE_HOME`` is set.
    4. ``~/.cache/spyres/data``.

    Args:
        explicit: Optional directory override.

    Returns:
        Resolved ``pathlib.Path`` to the physics data directory.
    """
    if explicit is not None:
        return pathlib.Path(explicit).expanduser().resolve()
    if env_dir := os.environ.get("SPYRES_DATA_DIR", "").strip():
        return pathlib.Path(env_dir).expanduser().resolve()
    if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        return (pathlib.Path(xdg).expanduser() / "spyres" / "data").resolve()
    return (pathlib.Path.home() / ".cache" / "spyres" / "data").resolve()


def _resolve_sibling_bundle_dir(
    explicit: str | pathlib.Path | None,
    env_var: str,
    subdir: str,
    data_dir: pathlib.Path | None,
) -> pathlib.Path:
    if explicit is not None:
        return pathlib.Path(explicit).expanduser().resolve()
    if raw := os.environ.get(env_var, "").strip():
        return pathlib.Path(raw).expanduser().resolve()
    base = data_dir if data_dir is not None else resolve_data_dir()
    return (base.parent / subdir).resolve()


def resolve_mesa_test_inputs_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-test-inputs-v2.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "MESA_DIR", "mesa_test_inputs", data_dir
    )


def resolve_mesa_histories_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-histories-v4.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "SPYRES_HISTORIES_DIR", "mesa_histories", data_dir
    )


def resolve_mesa_artifacts_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-artifacts-v2.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "SPYRES_ARTIFACTS_DIR", "mesa_artifacts", data_dir
    )


def resolve_mesa_module_hex_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-module-hex-v1.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "SPYRES_MODULE_HEX_DIR", "mesa_module_hex", data_dir
    )


@functools.lru_cache(maxsize=4)
def _read_bundles_toml(resolved_path: pathlib.Path) -> dict[str, Any]:
    return tomllib.loads(resolved_path.read_text(encoding="utf-8"))


def _parse_upstream_reference(ref: dict[str, Any]) -> UpstreamReference:
    """Parse one TOML table into an ``UpstreamReference`` instance."""
    return UpstreamReference(
        name=str(ref["name"]),
        version_number=str(ref["version_number"]),
        git_tag=str(ref["git_tag"]),
        git_commit=str(ref["git_commit"]),
        release_date=str(ref["release_date"]),
        zenodo_record=str(ref["zenodo_record"]),
        zenodo_doi=str(ref["zenodo_doi"]),
        archive=str(ref["archive"]),
        archive_md5=str(ref["archive_md5"]),
        sdk_version=str(ref["sdk_version"]),
        sdk_zenodo_record=str(ref["sdk_zenodo_record"]),
        compiler=str(ref["compiler"]),
        math_backend=str(ref["math_backend"]),
    )


def _normalize_release_tag(value: str) -> str:
    """Normalize MESA release identifiers such as ``r26.4.1`` to ``26.4.1``."""
    return value.strip().lstrip("r")


def load_upstream_reference(
    manifest_path: pathlib.Path | None = None,
) -> UpstreamReference:
    """Load ``[upstream_reference]`` metadata from ``bundles.toml``.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` manifest.

    Returns:
        Parsed ``UpstreamReference`` metadata for the default pinned release.
    """
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    return _parse_upstream_reference(raw["upstream_reference"])


def load_release_metadata(
    manifest_path: pathlib.Path | None = None,
    *,
    bundle_tag: str | None = None,
) -> ReleaseMetadata:
    """Load ``[release]`` metadata from ``bundles.toml``.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` manifest.
        bundle_tag: Optional release tag override (defaults to manifest tag).

    Returns:
        Parsed ``ReleaseMetadata`` with any tag override applied.
    """
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    rel = raw["release"]
    tag = bundle_tag if bundle_tag is not None else str(rel["tag"])
    return ReleaseMetadata(repo=str(rel["repo"]), tag=tag)


_REQUIRED_UPSTREAM_PROVENANCE_FIELDS: tuple[str, ...] = (
    "git_commit",
    "release_date",
    "zenodo_record",
    "zenodo_doi",
    "archive_md5",
    "sdk_version",
    "sdk_zenodo_record",
    "compiler",
    "math_backend",
)


def _match_upstream_entry(
    raw: dict[str, Any],
    want: str,
) -> dict[str, Any] | None:
    """Return matching manifest table for normalized release tag ``want``."""
    candidates = [
        raw["upstream_reference"],
        *raw.get("upstream_releases", ()),
    ]
    for cand in candidates:
        cand_tag = _normalize_release_tag(str(cand.get("git_tag", "")))
        cand_ver = _normalize_release_tag(str(cand.get("version_number", "")))
        if want in {cand_tag, cand_ver}:
            return dict(cand)
    return None


def resolve_upstream_reference(
    manifest_path: pathlib.Path | None = None,
    *,
    mesa_release: str | None = None,
    name: str | None = None,
    version_number: str | None = None,
    git_tag: str | None = None,
    git_commit: str | None = None,
    release_date: str | None = None,
    zenodo_record: str | None = None,
    zenodo_doi: str | None = None,
    archive: str | None = None,
    archive_md5: str | None = None,
    sdk_version: str | None = None,
    sdk_zenodo_record: str | None = None,
    compiler: str | None = None,
    math_backend: str | None = None,
) -> UpstreamReference:
    """Resolve upstream MESA provenance from ``bundles.toml`` or full fields.

    Matches ``mesa_release`` (or an overridden ``git_tag`` /
    ``version_number``) against ``[upstream_reference]`` and
    ``[[upstream_releases]]``. Unlisted releases raise ``ValueError`` unless
    every non-derivable provenance field required by :class:`UpstreamReference`
    is explicitly provided; fields from ``[upstream_reference]`` are never
    silently inherited across releases.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` manifest.
        mesa_release: Optional bare release selector (for example ``26.4.1``).
        name: Optional human-readable release name override.
        version_number: Optional ``data/version_number`` override.
        git_tag: Optional upstream git tag override.
        git_commit: Optional upstream git commit SHA override.
        release_date: Optional upstream release date (``YYYY-MM-DD``).
        zenodo_record: Optional upstream MESA Zenodo record ID.
        zenodo_doi: Optional upstream MESA Zenodo DOI string.
        archive: Optional upstream MESA archive filename.
        archive_md5: Optional upstream MESA archive MD5 checksum.
        sdk_version: Optional MESA SDK version override.
        sdk_zenodo_record: Optional MESA SDK Zenodo record ID.
        compiler: Optional Fortran compiler string.
        math_backend: Optional math backend identifier.

    Returns:
        Resolved ``UpstreamReference`` record.

    Raises:
        ValueError: If an unlisted release lacks any required provenance field
            or an empty release identifier is provided.
    """
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    explicit: dict[str, str | None] = {
        "name": name,
        "version_number": version_number,
        "git_tag": git_tag,
        "git_commit": git_commit,
        "release_date": release_date,
        "zenodo_record": zenodo_record,
        "zenodo_doi": zenodo_doi,
        "archive": archive,
        "archive_md5": archive_md5,
        "sdk_version": sdk_version,
        "sdk_zenodo_record": sdk_zenodo_record,
        "compiler": compiler,
        "math_backend": math_backend,
    }
    updates = {
        key: value for key, value in explicit.items() if value is not None
    }

    default_ref = raw["upstream_reference"]
    default_tag = _normalize_release_tag(str(default_ref.get("git_tag", "")))
    default_ver = _normalize_release_tag(
        str(default_ref.get("version_number", ""))
    )
    selector: str | None = mesa_release
    if selector is None and git_tag is not None:
        if _normalize_release_tag(git_tag) not in {default_tag, default_ver}:
            selector = git_tag
    if selector is None and version_number is not None:
        norm_ver = _normalize_release_tag(version_number)
        if norm_ver not in {default_tag, default_ver}:
            selector = version_number

    if selector is None:
        base = _parse_upstream_reference(default_ref)
        return dataclasses.replace(base, **updates) if updates else base

    want = _normalize_release_tag(selector)
    if not want:
        raise ValueError("Requested MESA release identifier must not be empty.")
    matched_raw = _match_upstream_entry(raw, want)
    if matched_raw is not None:
        base = _parse_upstream_reference(matched_raw)
        return dataclasses.replace(base, **updates) if updates else base

    missing = [
        field
        for field in _REQUIRED_UPSTREAM_PROVENANCE_FIELDS
        if not (explicit[field] and explicit[field].strip())  # type: ignore[union-attr]
    ]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Unknown MESA release {want!r} has no [upstream_reference] or "
            f"[[upstream_releases]] entry in {path.name}; add an "
            "[[upstream_releases]] entry or provide all required provenance "
            f"fields explicitly (missing: {missing_str})."
        )
    assert git_commit is not None
    assert release_date is not None
    assert zenodo_record is not None
    assert zenodo_doi is not None
    assert archive_md5 is not None
    assert sdk_version is not None
    assert sdk_zenodo_record is not None
    assert compiler is not None
    assert math_backend is not None
    return UpstreamReference(
        name=name if name is not None else f"MESA {want}",
        version_number=(
            version_number if version_number is not None else f"r{want}"
        ),
        git_tag=git_tag if git_tag is not None else want,
        git_commit=git_commit,
        release_date=release_date,
        zenodo_record=zenodo_record,
        zenodo_doi=zenodo_doi,
        archive=archive if archive is not None else f"mesa-{want}.zip",
        archive_md5=archive_md5,
        sdk_version=sdk_version,
        sdk_zenodo_record=sdk_zenodo_record,
        compiler=compiler,
        math_backend=math_backend,
    )


def load_release_config(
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
) -> UpstreamReleaseConfig:
    """Load canonical upstream MESA and GitHub release config with overrides.

    Args:
        manifest_path: Optional path to a ``bundles.toml`` manifest.
        mesa_release: Optional bare MESA release override.
        sdk_version: Optional MESA SDK version override.
        bundle_tag: Optional GitHub release bundle tag override.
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
        Combined ``UpstreamReleaseConfig`` instance.
    """
    upstream = resolve_upstream_reference(
        manifest_path,
        mesa_release=mesa_release,
        name=name,
        version_number=version_number,
        git_tag=git_tag,
        git_commit=git_commit,
        release_date=release_date,
        zenodo_record=zenodo_record,
        zenodo_doi=zenodo_doi,
        archive=archive,
        archive_md5=archive_md5,
        sdk_version=sdk_version,
        sdk_zenodo_record=sdk_zenodo_record,
        compiler=compiler,
        math_backend=math_backend,
    )
    release = load_release_metadata(manifest_path, bundle_tag=bundle_tag)
    return UpstreamReleaseConfig(upstream=upstream, release=release)


def load_bundles_manifest(
    manifest_path: pathlib.Path | None = None,
) -> tuple[str, str, tuple[ReleaseBundle, ...]]:
    """Parse ``bundles.toml`` into ``(repo, tag, bundles)``."""
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    rel = load_release_metadata(path)
    repo = rel.repo
    tag = rel.tag
    items: list[ReleaseBundle] = []
    for entry in raw["bundles"]:
        sentinels = tuple(str(p) for p in entry.get("sentinel_relpaths", ()))
        test_only = bool(entry.get("test_only", False))
        default_root = "mesa_test_inputs" if test_only else "data"
        items.append(
            ReleaseBundle(
                name=str(entry["name"]),
                archive=str(entry["archive"]),
                kind=str(entry["kind"]),
                target_relpath=str(entry["target_relpath"]),
                archive_sha256=str(entry["archive_sha256"]).lower(),
                archive_size_bytes=int(entry["archive_size_bytes"]),
                unpacked_sha256=str(entry.get("unpacked_sha256", "")).lower(),
                unpacked_size_bytes=int(entry["unpacked_size_bytes"]),
                test_only=test_only,
                description=str(entry.get("description", "")),
                sentinel_relpaths=sentinels,
                bundle_root=str(entry.get("bundle_root", default_root)),
                manifest_file=str(entry.get("manifest_file", "")),
                manifest_dir=str(path.parent),
                on_demand=bool(entry.get("on_demand", False)),
                environment_variable=str(entry.get("environment_variable", "")),
                environment_relpath=str(entry.get("environment_relpath", "")),
                source_doi=str(entry.get("source_doi", "")),
                license=str(entry.get("license", "")),
                citation=str(entry.get("citation", "")),
            )
        )
    return repo, tag, tuple(items)


def load_embedded_ionization_asset(
    manifest_path: pathlib.Path | None = None,
) -> EmbeddedIonizationAsset:
    """Load ``[embedded_ionization]`` provenance from ``bundles.toml``."""
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    ion = raw["embedded_ionization"]
    return EmbeddedIonizationAsset(
        name=str(ion["name"]),
        format=str(ion["format"]),
        crate_relpath=str(ion["crate_relpath"]),
        manifest_relpath=str(ion["manifest_relpath"]),
        builder_script=str(ion["builder_script"]),
        make_target=str(ion["make_target"]),
        source_dir=str(ion["source_dir"]),
        source_tarball=str(ion["source_tarball"]),
        file_prefix=str(ion["file_prefix"]),
        z1_suffix=str(ion["z1_suffix"]),
        z1_suffix_choices=tuple(str(s) for s in ion["z1_suffix_choices"]),
        sha256=str(ion["sha256"]).lower(),
        size_bytes=int(ion["size_bytes"]),
        ion_version=int(ion["ion_version"]),
        min_version=int(ion["min_version"]),
        num_tables=int(ion["num_tables"]),
        num_vals=int(ion["num_vals"]),
        num_log_qs=int(ion["num_log_qs"]),
        log_q_min=float(ion["log_q_min"]),
        log_q_max=float(ion["log_q_max"]),
        del_log_q=float(ion["del_log_q"]),
        num_log_ts=int(ion["num_log_ts"]),
        log_t_min=float(ion["log_t_min"]),
        log_t_max=float(ion["log_t_max"]),
        del_log_t=float(ion["del_log_t"]),
        value_scale=int(ion["value_scale"]),
        description=str(ion.get("description", "")),
    )


def resolve_mesa_astero_tracks_dir(
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the unpacked ``mesa-astero-tracks-v1.tar.zst`` root (``#430``).

    Args:
        data_dir: Optional physics data directory; defaults to
            :func:`resolve_data_dir`.

    Returns:
        ``<data_dir>/mesa_astero_tracks``, holding
        ``astero/<case>/track_NNNN.data``.
    """
    base = data_dir if data_dir is not None else resolve_data_dir()
    return (base / "mesa_astero_tracks").resolve()


def _resolve_bundle_target_root(
    bundle: ReleaseBundle,
    data_root: pathlib.Path,
    test_root: pathlib.Path,
) -> pathlib.Path:
    if bundle.bundle_root == "mesa_test_inputs":
        return test_root
    if bundle.bundle_root == "mesa_histories":
        return resolve_mesa_histories_dir(data_dir=data_root)
    if bundle.bundle_root == "mesa_artifacts":
        return resolve_mesa_artifacts_dir(data_dir=data_root)
    if bundle.bundle_root == "mesa_module_hex":
        return resolve_mesa_module_hex_dir(data_dir=data_root)
    return data_root


def bundle_environment(
    data_dir: str | pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
) -> dict[str, str]:
    """Environment variables that point upstream's data controls at bundles.

    Some upstream data is not shipped with MESA and is located through an
    environment variable read when the control is blank, such as
    ``$MESA_OP_MONO_DATA_PATH`` for ``op_mono_data_path``
    (``star/job/run_star_support.f90:407-417``). A bundle that declares
    ``environment_variable`` maps it to ``environment_relpath`` inside its
    install root once the bundle is installed.

    Args:
        data_dir: Physics data directory (defaults to
            :func:`resolve_data_dir`).
        manifest_path: Optional ``bundles.toml`` path.

    Returns:
        ``{variable: absolute path}`` for every installed bundle that
        declares an environment variable.
    """
    if TYPE_CHECKING:
        from spyres.data import verify
    elif __package__:
        from spyres.data import verify
    else:
        sys.modules.setdefault("fetch", sys.modules[__name__])
        import verify

    data_root = resolve_data_dir(data_dir)
    test_root = resolve_mesa_test_inputs_dir(data_dir=data_root)
    out: dict[str, str] = {}
    for b in load_bundles_manifest(manifest_path)[2]:
        if not b.environment_variable:
            continue
        root = _resolve_bundle_target_root(b, data_root, test_root)
        if verify.is_bundle_ready(root, b):
            out[b.environment_variable] = str(root / b.environment_relpath)
    return out


def select_bundles(
    bundles: Sequence[ReleaseBundle],
    *,
    include_test_inputs: bool = False,
    names: Sequence[str] | None = None,
) -> tuple[ReleaseBundle, ...]:
    """Choose the bundles an operation acts on.

    Args:
        bundles: Every declared bundle.
        include_test_inputs: Include ``test_only`` bundles. Ignored when
            ``names`` is given.
        names: Explicit bundle names. Only these are selected, whether or
            not they are ``test_only`` or ``on_demand``.

    Returns:
        The selected bundles in declaration order. Without ``names``,
        ``on_demand`` bundles are never selected.

    Raises:
        ValueError: If a name in ``names`` is not a declared bundle.
    """
    if names:
        known = {b.name for b in bundles}
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(
                f"Unknown bundle name(s) {', '.join(unknown)}; "
                f"declared bundles: {', '.join(sorted(known))}"
            )
        return tuple(b for b in bundles if b.name in set(names))
    return tuple(
        b
        for b in bundles
        if not b.on_demand and (include_test_inputs or not b.test_only)
    )


def fetch_bundles(
    *,
    dest: str | pathlib.Path | None = None,
    include_test_inputs: bool = False,
    mesa_test_dest: str | pathlib.Path | None = None,
    source_dir: str | pathlib.Path | None = None,
    base_url: str | None = None,
    quiet: bool = False,
    names: Sequence[str] | None = None,
) -> pathlib.Path:
    """Ensure all required ``data-v1`` bundles are verified and unpacked.

    Args:
        dest: Physics table destination directory (defaults to
            ``resolve_data_dir()``).
        include_test_inputs: Also fetch MESA 26.4.1 test-input, history, and
            module-hex verification bundles.
        mesa_test_dest: Destination directory for ``mesa_test_inputs``.
        source_dir: Optional local directory containing pre-downloaded
            archives (``.zst``, or ``.xz`` for verbatim upstream archives) for
            offline/staging installation.
        base_url: Optional override for the GitHub Release download base URL.
        quiet: Suppress progress lines when ``True``.
        names: Explicit bundle names to fetch instead of the default
            selection. This is the only way to fetch an ``on_demand``
            bundle (see :func:`select_bundles`).

    Returns:
        Resolved physics data directory ``pathlib.Path``.
    """
    if TYPE_CHECKING:
        from spyres.data import verify
    elif __package__:
        from spyres.data import verify
    else:
        sys.modules.setdefault("fetch", sys.modules[__name__])
        import verify

    data_root = resolve_data_dir(dest)
    test_root = resolve_mesa_test_inputs_dir(mesa_test_dest, data_dir=data_root)
    repo, tag, bundles = load_bundles_manifest()
    env_url = os.environ.get("SPYRES_DATA_URL", "").strip()
    release_base = (
        base_url.rstrip("/")
        if base_url
        else (
            env_url.rstrip("/")
            if env_url
            else f"https://github.com/{repo}/releases/download/{tag}"
        )
    )
    local_src = (
        pathlib.Path(source_dir).expanduser().resolve()
        if source_dir is not None
        else None
    )

    if not quiet:
        try:
            ref = load_upstream_reference()
            print(
                f"[spyres-data] reference: {ref.summary_line()}",
                flush=True,
            )
        except (KeyError, OSError):
            pass

    for bundle in select_bundles(
        bundles, include_test_inputs=include_test_inputs, names=names
    ):
        target_root = _resolve_bundle_target_root(bundle, data_root, test_root)
        if verify.is_bundle_ready(target_root, bundle):
            if not quiet:
                print(
                    f"[spyres-data] {bundle.name}: ready ({target_root})",
                    flush=True,
                )
            continue

        if local_src is not None and (local_src / bundle.archive).is_file():
            arc_path = local_src / bundle.archive
            remove_after = False
            if not quiet:
                print(
                    f"[spyres-data] {bundle.name}: unpacking from "
                    f"local archive {arc_path.name} ...",
                    flush=True,
                )
        else:
            url = f"{release_base}/{bundle.archive}"
            dl_dir = target_root / ".downloads"
            arc_path = dl_dir / bundle.archive
            remove_after = True
            mb = bundle.archive_size_bytes / 1.0e6
            if not quiet:
                print(
                    f"[spyres-data] {bundle.name}: downloading "
                    f"{bundle.archive} ({mb:.1f} MB) ...",
                    flush=True,
                )
            _archive._download_archive(url, arc_path, bundle.archive_size_bytes)

        _archive._install_archive(arc_path, target_root, bundle)
        if remove_after and arc_path.exists():
            arc_path.unlink()
        if not quiet:
            print(
                f"[spyres-data] {bundle.name}: verified & unpacked",
                flush=True,
            )

    return data_root


if __name__ == "__main__":
    if TYPE_CHECKING:
        from spyres.data import cli as _data_cli
    elif __package__:
        from spyres.data import cli as _data_cli
    else:
        sys.modules.setdefault("fetch", sys.modules[__name__])
        import cli as _data_cli
    raise SystemExit(_data_cli.main())
