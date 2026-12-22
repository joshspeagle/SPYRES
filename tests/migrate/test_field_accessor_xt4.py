# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-check Rust XT4 field catalogs against migration-map TOML rows."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STAR_TOML = REPO_ROOT / "benchmarks/migration_map/fields_star.toml"
BINARY_TOML = REPO_ROOT / "benchmarks/migration_map/fields.toml"
STAR_RS = REPO_ROOT / "crates/spyres-star/src/state/field_accessor.rs"
BINARY_RS = REPO_ROOT / "crates/spyres-binary/src/system/field_accessor.rs"

_ENTRY_RE = re.compile(
    r"FieldDescriptor\s*\{\s*"
    r'mesa_name:\s*"((?:\\.|[^"\\])*)",\s*'
    r'status:\s*"((?:\\.|[^"\\])*)",\s*'
    r'transform:\s*"((?:\\.|[^"\\])*)",\s*'
    r"issues:\s*&\[([^\]]*)\],\s*"
    r"readable:\s*(true|false),\s*"
    r'unavailable_reason:\s*"((?:\\.|[^"\\])*)",\s*'
    r"\}",
    re.S,
)
_STR_RE = re.compile(r'"((?:\\.|[^"\\])*)"')


def _unescape(raw: str) -> str:
    return raw.replace('\\"', '"').replace("\\\\", "\\")


def _parse_catalog(rs_path: Path, const_name: str) -> list[dict[str, object]]:
    text = rs_path.read_text(encoding="utf-8")
    marker = f"pub const {const_name}: &[FieldDescriptor] = &["
    start = text.index(marker) + len(marker)
    end = text.index("];", start)
    block = text[start:end]
    parsed: list[dict[str, object]] = []
    for match in _ENTRY_RE.finditer(block):
        issues = tuple(
            _unescape(m.group(1)) for m in _STR_RE.finditer(match.group(4))
        )
        parsed.append(
            {
                "mesa_name": _unescape(match.group(1)),
                "status": _unescape(match.group(2)),
                "transform": _unescape(match.group(3)),
                "issues": issues,
                "readable": match.group(5) == "true",
                "unavailable_reason": _unescape(match.group(6)),
            }
        )
    return parsed


def _assert_catalog_matches_toml(
    rs_path: Path,
    const_name: str,
    toml_path: Path,
    expected_count: int,
    suite: str,
) -> None:
    toml_rows = tomllib.loads(toml_path.read_text(encoding="utf-8"))["rows"]
    assert len(toml_rows) == expected_count

    catalog = _parse_catalog(rs_path, const_name)
    assert len(catalog) == expected_count

    seen_norm: set[str] = set()
    by_name: dict[str, dict[str, object]] = {}
    for entry in catalog:
        mesa_name = str(entry["mesa_name"])
        assert mesa_name not in by_name, f"duplicate catalog row {mesa_name}"
        low = mesa_name.strip().lower()
        prefix = f"{suite}:"
        norm = low[len(prefix) :] if low.startswith(prefix) else low
        assert norm not in seen_norm, f"duplicate normalized key {norm}"
        seen_norm.add(norm)
        by_name[mesa_name] = entry

    assert len(by_name) == expected_count
    for row in toml_rows:
        mesa_name = str(row["mesa_name"])
        assert mesa_name in by_name, f"missing catalog row {mesa_name}"
        entry = by_name[mesa_name]
        status = str(row["status"])
        transform = str(row.get("transform", ""))
        issues = tuple(
            str(item) for item in row.get("issues", []) if str(item) != "#2058"
        )

        assert entry["status"] == status
        assert entry["transform"] == transform
        assert entry["issues"] == issues

        readable = bool(entry["readable"])
        reason = str(entry["unavailable_reason"])
        if status != "ported":
            assert not readable, f"non-ported row {mesa_name} marked readable"
        if readable:
            assert reason == "", f"readable row {mesa_name} has reason"
        else:
            assert reason.strip() != "", (
                f"unavailable row {mesa_name} missing reason"
            )


def test_star_field_catalog_covers_all_1079_toml_rows() -> None:
    """Every row of fields_star.toml matches STAR_FIELD_CATALOG bijectively."""
    _assert_catalog_matches_toml(
        STAR_RS, "STAR_FIELD_CATALOG", STAR_TOML, 1_079, "star"
    )


def test_binary_field_catalog_covers_all_169_toml_rows() -> None:
    """Every row of fields.toml matches BINARY_FIELD_CATALOG bijectively."""
    _assert_catalog_matches_toml(
        BINARY_RS, "BINARY_FIELD_CATALOG", BINARY_TOML, 169, "binary"
    )


def test_star_and_binary_field_views_live_pyo3() -> None:
    """Live PyO3 field views enforce read-only access and structured errors."""
    from typing import Any

    import numpy as np
    import pytest

    from spyres import _rust

    # New XT4 exports are not yet stubbed in src/spyres/_rust.pyi.
    rust: Any = _rust

    assert len(rust.star_field_catalog()) == 1_079
    assert len(rust.binary_field_catalog()) == 169
    assert len(rust.StarFieldView.catalog()) == 1_079
    assert len(rust.BinaryFieldView.catalog()) == 169

    star_public = sorted(
        name for name in dir(rust.StarFieldView) if not name.startswith("_")
    )
    binary_public = sorted(
        name for name in dir(rust.BinaryFieldView) if not name.startswith("_")
    )
    assert star_public == ["catalog", "get"]
    assert binary_public == ["catalog", "get"]

    model = _rust.RustStarModel.from_zams(1.0, 0.02, eval_hydro=True)
    model.set_phot_info()
    view = rust.StarFieldView(model)

    star_age = view.get("star_age")
    assert isinstance(star_age, float)
    assert view.get("STAR:Star_Age") == star_age
    assert rust.star_get_field(model, "star_age") == star_age
    assert isinstance(view.get("tau_factor"), float)

    lnd = view.get("lnd")
    assert isinstance(lnd, np.ndarray)
    assert lnd.ndim == 1
    assert lnd.flags.writeable is False

    xa = view.get("xa")
    assert isinstance(xa, np.ndarray)
    assert xa.ndim == 2
    assert xa.flags.writeable is False

    extra_names = view.get("extra_profile_col_names")
    assert isinstance(extra_names, tuple)

    with pytest.raises(KeyError):
        view.get("definitely_not_a_mesa_field")
    with pytest.raises(ValueError, match="headless_plotting"):
        view.get("star:pg")
    with pytest.raises(ValueError, match="#1698"):
        view.get("star:mass_correction_start")
    profile_extra = view.get("star:profile_extra")
    assert isinstance(profile_extra, np.ndarray)
    assert profile_extra.shape == (int(view.get("nz")), 0)
    assert profile_extra.flags.writeable is False
    profile_extra_names = view.get("star:profile_extra_name")
    assert isinstance(profile_extra_names, tuple)
    assert len(profile_extra_names) == 100
    assert profile_extra_names[0] == "profile_extra_1"

    bin_sys = _rust.RustBinarySystem.new_point_mass(model, 1.4, 2.0)
    bview = rust.BinaryFieldView(bin_sys)

    sep = bview.get("separation")
    assert isinstance(sep, float)
    assert bview.get("BINARY:Star_Age") == rust.binary_get_field(
        bin_sys, "star_age"
    )
    rl = bview.get("rl")
    assert isinstance(rl, np.ndarray)
    assert rl.shape == (2,)
    assert rl.flags.writeable is False

    with pytest.raises(KeyError):
        bview.get("definitely_not_a_binary_field")
    with pytest.raises(ValueError, match="nested StarModel"):
        bview.get("s_donor")
    with pytest.raises(ValueError, match="headless_plotting"):
        bview.get("pg")
