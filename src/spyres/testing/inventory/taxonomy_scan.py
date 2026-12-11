# SPDX-License-Identifier: GPL-3.0-or-later
"""Rust/Python test discovery, kind detection, and oracle-provenance scanner."""

from __future__ import annotations

import ast
import pathlib
import re
from typing import cast

from spyres.testing.inventory import taxonomy_types

_ISSUE_RE = re.compile(r"#\d+")


_RUST_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


_RUST_TEST_ATTR_RE = re.compile(
    r"#\[\s*(?:core::prelude::\w+::|tokio::)?test(?:\s*\([^\)]*\))?\s*\]"
)


_RUST_TEST_KIND_RE = re.compile(
    r"^\s*//!?\s*@test-kind:\s*(oracle|invariant|regression)\s*$",
    flags=re.MULTILINE,
)


_HEX64_RE = re.compile(r"0[xX][0-9a-fA-F][0-9a-fA-F_]{11,}")


_FN_TEST_DEF_RE = re.compile(r"\b(fn|def)\s+test_[A-Za-z0-9_]+\b")


_RUST_MOD_COMMON_RE = re.compile(
    r"(?:\bmod\s+common\s*;|\buse\s+crate::common\b)"
)


_MESA_PKGS = (
    "adipls|astero|atm|auto_diff|binary|chem|colors|const|eos|gyre|"
    "interp_1d|interp_2d|ionization|kap|math|mtx|net|neu|num|rates|"
    "star|star_data|turb|utils"
)


_REPO_ORACLE_PATH_RE = re.compile(
    r"(?:benchmarks/(?:fortran_mesa|history_harness/reference_histories|"
    r"module_hex)/[\w./{},\*-]+"
    r"|tests/fixtures/golden/[\w./{},\*-]+"
    r"|crates/spyres-[a-z0-9_-]+/tests/data/[\w./{},\*-]+)"
)


_MESA_TEST_INPUTS_ANCHOR_RE = re.compile(
    r"\bmesa_test_inputs\b.*\b(?:defaults|history\.data|inlist|profile|"
    r"test_output)\b|\b(?:defaults|history\.data|inlist|profile|test_output)"
    r"\b.*\bmesa_test_inputs\b"
)


_BUNDLE_ORACLE_ID_RE = re.compile(
    r"\b(?:mesa-module-hex-v1(?:\.tar\.zst)?|mesa-replay-v1(?:\.tar\.zst)?|"
    r"SPYRES_ADIPLS_CAPTURES|SPYRES_PULSE_TAP_DIR|mesa-astero-tracks)\b"
)


_UPSTREAM_MESA_ANCHOR_RE = re.compile(
    rf"\b(?:{_MESA_PKGS})/"
    r"(?:test/test_output[\w.-]*|test/src/[\w./{},\*-]+|"
    r"test/LOGS/[\w./{},\*-]+|test_suite/[\w./{},\*-]+|"
    r"private/[\w./-]+|public/[\w./-]+|data/[\w./-]+)"
)


_GOLDEN_VERSION_RE = re.compile(
    r"(?:version_number|mesa_version_number|spyres_version|flexmesa_version)",
    flags=re.IGNORECASE,
)


_MESA_ORIGIN_RE = re.compile(
    r"(?:\bmesa\b|\bmesa_[A-Za-z0-9_]+|\br?26\.4\.1\b|\bgfortran\b|\bcrmath\b)",
    flags=re.IGNORECASE,
)


_ORACLE_CODE_SIGNALS_RE = re.compile(
    r"("
    r"benchmarks/fortran_mesa|"
    r"fortran_mesa|"
    r"fixtures/golden|"
    r"module_hex|"
    r"reference_histories|"
    r"\bmesa_histories\b|"
    r"mesa-astero-tracks|"
    r"SPYRES_ADIPLS_CAPTURES|"
    r"SPYRES_PULSE_TAP_DIR|"
    r"resolve_mesa_test_inputs_dir|"
    r"require_mesa_test_inputs_dir|"
    r"evaluate_defaults_parity|"
    r"load_upstream_reference|"
    r"load_golden_outputs|"
    r"parse_golden_file|"
    r"data/pulse_fortran_format|"
    r"data/[\w./-]+\.replay|"
    r"fmt_oracle_expected\.txt|"
    r"tests/data/mesa_26_4_1_|"
    r"mesa_26_4_1_gyre_|"
    r"history\.data|"
    r"test_output|"
    r"zams_model0|"
    r"lina_26_4_1|"
    r"\bGroup1_solar\b|"
    r"(?:^|[^A-Za-z0-9])_?GOLDEN_[A-Z0-9_]+|"
    r"(?:^|[^A-Za-z0-9])_?golden(?:_|_output|_rows|_cases|_pts|_roots|"
    r"_values|_reference|_references|_test_output|_bools|_nums|_cno|"
    r"_table|_sin_root|_value|_baseline|_parity|_direct|_logs|_powers|"
    r"_inverse|_sections|_test_|_mods|_rsp|_oracle)[A-Za-z0-9_]*|"
    r"match(?:es)?_(?:upstream_|fortran_|mesa_)?golden"
    r")"
)


_PYTEST_MARK_ATTR = "pytestmark"


def _scan_rust_code(text: str, *, strip_strings: bool) -> str:
    """Strip Rust comments (and optionally string literals) safely."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if text[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif text[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append(" ")
            i = j
            continue
        # Skip Rust char literals like `'"'` so they do not start strings.
        if ch == "'" and i + 2 < n:
            if text[i + 1] == "\\":
                end_q = text.find("'", i + 2)
                if (
                    end_q != -1
                    and end_q - i <= 10
                    and "\n" not in text[i:end_q]
                ):
                    out.append(" " if strip_strings else text[i : end_q + 1])
                    i = end_q + 1
                    continue
            elif text[i + 1] != "'" and text[i + 2] == "'":
                out.append(" " if strip_strings else text[i : i + 3])
                i += 3
                continue
        if ch in ("r", "b", "c") and (
            i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            k = i + 1
            if ch in ("b", "c") and k < n and text[k] == "r":
                k += 1
            if (ch == "r" or k > i + 1) and k < n:
                hashes = 0
                while k < n and text[k] == "#":
                    hashes += 1
                    k += 1
                if k < n and text[k] == '"':
                    closing = '"' + ("#" * hashes)
                    end = text.find(closing, k + 1)
                    j = n if end == -1 else end + len(closing)
                    out.append(" " if strip_strings else text[i:j])
                    i = j
                    continue
        if ch == '"' or (
            ch in ("b", "c")
            and i + 1 < n
            and text[i + 1] == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            q = i if ch == '"' else i + 1
            j = q + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(" " if strip_strings else text[i:j])
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_rust_comments(text: str) -> str:
    """Strip Rust `//` and nested `/* ... */` comments outside literals."""
    return _scan_rust_code(text, strip_strings=False)


def _ast_div_path_parts(expr: ast.expr) -> list[str] | None:
    """Return joined constant path parts for `base / 'a' / 'b'` chains."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        if isinstance(expr.right, ast.Constant) and isinstance(
            expr.right.value, str
        ):
            left_parts = _ast_div_path_parts(expr.left)
            if left_parts is not None:
                return [*left_parts, expr.right.value]
            return [expr.right.value]
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    return None


def _strip_python_comments_and_docstrings(
    text: str,
    *,
    strip_strings: bool = False,
) -> str:
    """Strip Python `#` comments, docstrings, and optional string literals."""
    tree = ast.parse(text)
    joined_paths: list[str] = []
    if not strip_strings:
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                parts = _ast_div_path_parts(node)
                if parts and len(parts) >= 2:
                    joined_paths.append("/".join(parts))
    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ) and (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body[0].value.value = ""
        if (
            strip_strings
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
        ):
            node.value = ""
    lines: list[str] = []
    for raw in ast.unparse(tree).splitlines():
        stripped = raw.lstrip()
        if not stripped.startswith("#"):
            lines.append(raw)
    if joined_paths:
        lines.extend(repr(p) for p in joined_paths)
    return "\n".join(lines)


def discover_test_files(repo_root: pathlib.Path) -> list[str]:
    """Discover all Rust integration and Python test files deterministically.

    Args:
        repo_root: Repository root directory (follows top-level symlinks).

    Returns:
        Sorted list of POSIX paths relative to ``repo_root``.
    """
    discovered: list[str] = []
    crates_dir = repo_root / "crates"
    if crates_dir.exists():
        resolved_crates = crates_dir.resolve()
        for crate_dir in sorted(resolved_crates.iterdir()):
            if not crate_dir.is_dir():
                continue
            tests_dir = (crate_dir / "tests").resolve()
            if not tests_dir.is_dir():
                continue
            for rs_file in sorted(tests_dir.rglob("*.rs")):
                if not rs_file.is_file():
                    continue
                rel = rs_file.relative_to(tests_dir)
                parts = rel.parts
                if "common" in parts or rs_file.name == "mod.rs":
                    continue
                if (
                    len(parts) >= 2
                    and rs_file.name == "main.rs"
                    and count_tests_in_file(rs_file) == 0
                ):
                    continue
                discovered.append(
                    f"crates/{crate_dir.name}/tests/{rel.as_posix()}"
                )

    tests_root = repo_root / "tests"
    if tests_root.exists():
        resolved_tests = tests_root.resolve()
        for py_file in sorted(resolved_tests.rglob("*.py")):
            if not py_file.is_file():
                continue
            name = py_file.name
            if not (name.startswith("test_") or name.endswith("_test.py")):
                continue
            rel = py_file.relative_to(resolved_tests)
            discovered.append(f"tests/{rel.as_posix()}")

    return sorted(discovered)


def count_tests_in_file(path: pathlib.Path) -> int:
    """Count declared test functions in a Rust or Python test file.

    Args:
        path: Absolute path to a ``.rs`` or ``.py`` test file.

    Returns:
        Number of test functions found (``#[test]`` or ``proptest!`` `fn`s in
        Rust; top-level and class ``test_*`` functions in Python).
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        code = _strip_rust_comments(text)
        attr_count = len(_RUST_TEST_ATTR_RE.findall(code))
        proptest_fns = 0
        for match in re.finditer(r"proptest!\s*\{", code):
            depth = 1
            idx = match.end()
            while idx < len(code) and depth > 0:
                if code[idx] == "{":
                    depth += 1
                elif code[idx] == "}":
                    depth -= 1
                idx += 1
            block = code[match.end() : idx]
            proptest_fns += len(re.findall(r"\bfn\s+\w+\s*\(", block))
        return attr_count + proptest_fns

    if path.suffix == ".py":
        tree = ast.parse(text, filename=str(path))
        count = 0
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("test_"):
                count += 1
            elif isinstance(node, ast.ClassDef) and node.name.startswith(
                "Test"
            ):
                for item in node.body:
                    if isinstance(
                        item, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and item.name.startswith("test_"):
                        count += 1
        return count

    raise ValueError(f"Unsupported test file extension: {path}")


def _extract_pytest_mark_name(expr: ast.expr) -> str | None:
    """Return marker name if ``expr`` looks like ``pytest.mark.<name>(...)``."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "mark"
        and isinstance(target.value.value, ast.Name)
        and target.value.value.id == "pytest"
    ):
        return target.attr
    return None


def detect_inline_test_kind(
    path: pathlib.Path,
) -> tuple[taxonomy_types.TestKind | None, str | None]:
    """Detect optional file-level taxonomy marker inside a Rust or Python file.

    Args:
        path: Path to a test file.

    Returns:
        Pair ``(kind, error)``. ``kind`` is ``None`` if no file-level marker is
        present or on conflict; ``error`` describes conflicting markers if any.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        found = sorted(set(_RUST_TEST_KIND_RE.findall(text)))
        if not found:
            return (None, None)
        if len(found) > 1:
            return (None, f"conflicting @test-kind tags: {found}")
        return (cast(taxonomy_types.TestKind, found[0]), None)

    if path.suffix == ".py":
        tree = ast.parse(text, filename=str(path))
        kinds: set[str] = set()
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(t, ast.Name) and t.id == _PYTEST_MARK_ATTR
                for t in node.targets
            ):
                continue
            items = (
                list(node.value.elts)
                if isinstance(node.value, (ast.List, ast.Tuple))
                else [node.value]
            )
            for item in items:
                mark = _extract_pytest_mark_name(item)
                if mark in taxonomy_types.VALID_KINDS:
                    kinds.add(mark)
        if not kinds:
            return (None, None)
        if len(kinds) > 1:
            return (
                None,
                "conflicting module pytestmark taxonomy kinds: "
                f"{sorted(kinds)}",
            )
        return (cast(taxonomy_types.TestKind, next(iter(kinds))), None)

    return (None, None)


def _read_non_comment_code(
    path: pathlib.Path,
    *,
    strip_strings: bool = False,
    strip_test_fn_names: bool = False,
    include_rust_common: bool = False,
) -> str:
    """Return code with comments and optional strings/test names stripped."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        code = _scan_rust_code(text, strip_strings=strip_strings)
        if include_rust_common and _RUST_MOD_COMMON_RE.search(code):
            for cand in (
                path.parent / "common" / "mod.rs",
                path.parent / "common.rs",
                path.parent.parent / "common" / "mod.rs",
            ):
                if cand.is_file():
                    code += "\n" + _scan_rust_code(
                        cand.read_text(encoding="utf-8"),
                        strip_strings=strip_strings,
                    )
    elif path.suffix == ".py":
        code = _strip_python_comments_and_docstrings(
            text, strip_strings=strip_strings
        )
    else:
        return ""
    if strip_test_fn_names:
        code = _FN_TEST_DEF_RE.sub(lambda m: f"{m.group(1)} _test_fn", code)
    return code


def file_has_oracle_evidence(path: pathlib.Path) -> bool:
    """Return ``True`` when code cites MESA oracle artifacts or hex tables."""
    code = _read_non_comment_code(
        path,
        strip_strings=False,
        strip_test_fn_names=False,
        include_rust_common=True,
    )
    if not code:
        return False
    if _ORACLE_CODE_SIGNALS_RE.search(code):
        return True
    return bool(_HEX64_RE.search(code))


def _expand_brace_paths(pattern: str) -> list[str]:
    """Expand a single `{a,b,c}` brace group in a repository path pattern."""
    start = pattern.find("{")
    if start == -1:
        return [pattern]
    end = pattern.find("}", start)
    if end == -1:
        return [pattern]
    prefix = pattern[:start]
    suffix = pattern[end + 1 :]
    options = [
        opt.strip()
        for opt in pattern[start + 1 : end].split(",")
        if opt.strip()
    ]
    if not options:
        return [pattern]
    return [f"{prefix}{opt}{suffix}" for opt in options]


def _verify_golden_fixture_origin(
    golden_path: pathlib.Path,
    rel_label: str,
) -> str | None:
    """Check header metadata on a `tests/fixtures/golden/` file for origin."""
    if not golden_path.is_file():
        return None
    snippet = "\n".join(
        golden_path.read_text(encoding="utf-8", errors="replace").splitlines()[
            :120
        ]
    )
    low = snippet.lower()
    has_mesa_origin = bool(_MESA_ORIGIN_RE.search(snippet))
    if ("self-generated" in low or "regression snapshot" in low) and (
        not has_mesa_origin
    ):
        return (
            f"cited golden fixture {rel_label!r} looks self-generated "
            "rather than MESA-origin"
        )
    has_version_hdr = bool(_GOLDEN_VERSION_RE.search(snippet))
    has_json_meta = "compiler_executable" in snippet or (
        "total_packages_in_install" in snippet
    )
    if has_version_hdr or has_json_meta:
        # `rsp_*_cycle0.mod` is a starting model at pre-release a108d91.
        is_rsp_cycle0 = golden_path.name.endswith("_cycle0.mod") and (
            "'a108d91'" in snippet
        )
        if not is_rsp_cycle0 and not has_mesa_origin:
            return (
                f"cited golden fixture {rel_label!r} declares version/metadata "
                "without MESA 26.4.1 origin"
            )
    elif snippet.lstrip().startswith("#") and (
        "spyres" in low or "flexmesa" in low
    ):
        if not has_mesa_origin:
            return (
                f"cited golden fixture {rel_label!r} header mentions "
                "SPYRES/FlexMESA without MESA 26.4.1 origin"
            )
    return None


def _verify_replay_fixture_origin(
    replay_path: pathlib.Path,
    rel_label: str,
) -> str | None:
    """Check header metadata on a cited `.replay` fixture for MESA origin."""
    if not replay_path.is_file():
        return None
    snippet = "\n".join(
        replay_path.read_text(encoding="utf-8", errors="replace").splitlines()[
            :40
        ]
    )
    low = snippet.lower()
    has_mesa_origin = bool(_MESA_ORIGIN_RE.search(snippet))
    if ("self-generated" in low or "regression snapshot" in low) and (
        not has_mesa_origin
    ):
        return (
            f"cited replay fixture {rel_label!r} looks self-generated "
            "rather than MESA-origin"
        )
    if not re.search(
        r"^\s*#\s*mesa_version:\s*r?26\.4\.1\b",
        snippet,
        flags=re.MULTILINE | re.IGNORECASE,
    ):
        return (
            f"cited replay fixture {rel_label!r} declares replay data "
            "without MESA 26.4.1 origin"
        )
    return None


def _path_tokens_for_code_check(rel: str) -> tuple[str, ...]:
    """Return concrete path or filename markers expected in test code."""
    clean = rel.rstrip("/")
    pure = pathlib.PurePosixPath(clean)
    name = pure.name
    tokens: list[str] = [clean]
    if "*" not in clean and "?" not in clean:
        tokens.append(name)
        if len(pure.parts) >= 2:
            tokens.append(f"{pure.parent.name}/{name}")
        if pure.suffix in {".tsv", ".txt", ".data", ".mod"}:
            tokens.append(pure.stem)
        if clean.startswith("crates/") and "/tests/data/" in clean:
            after_tests = clean.split("/tests/", 1)[1]
            tokens.append(after_tests)
            tokens.append(pure.name)
    else:
        parent = clean
        for idx, part in enumerate(pure.parts):
            if "*" in part or "?" in part:
                parent = "/".join(pure.parts[:idx])
                stem_prefix = part.split("*", 1)[0].split("?", 1)[0]
                stem_suffix = part.rsplit("*", 1)[-1].rsplit("?", 1)[-1]
                if stem_prefix and len(stem_prefix) >= 4:
                    tokens.append(stem_prefix)
                if stem_suffix and len(stem_suffix) >= 5:
                    tokens.append(stem_suffix)
                break
        if parent:
            tokens.append(parent)
            if len(pathlib.PurePosixPath(parent).parts) >= 2:
                p_pure = pathlib.PurePosixPath(parent)
                tokens.append(f"{p_pure.parent.name}/{p_pure.name}")
    if clean.startswith("tests/fixtures/golden/"):
        sub = clean[len("tests/fixtures/golden/") :]
        pkg = sub.split("/", 1)[0]
        if pkg:
            tokens.extend(
                (
                    f"golden/{pkg}",
                    f"golden_{pkg}",
                    "load_golden_outputs",
                    "parse_golden_file",
                )
            )
        if name == "test_output.txt":
            tokens.extend(("test_output.txt", "test_output", "GOLDEN"))
    return tuple(dict.fromkeys(t for t in tokens if t))


def validate_oracle_provenance(
    repo_root: pathlib.Path,
    rec: taxonomy_types.TestFileRecord,
    full_path: pathlib.Path,
) -> list[str]:
    """Validate MESA-origin provenance artifact, existence, and code linkage."""
    prov = rec.provenance.strip()
    errors: list[str] = []
    if not prov:
        errors.append(
            f"{rec.path}: kind='oracle' requires non-empty provenance"
        )
        if not file_has_oracle_evidence(full_path):
            errors.append(
                f"{rec.path}: kind='oracle' lacks code-level MESA oracle "
                "evidence"
            )
        return errors

    has_anchor = bool(
        _REPO_ORACLE_PATH_RE.search(prov)
        or _BUNDLE_ORACLE_ID_RE.search(prov)
        or _MESA_TEST_INPUTS_ANCHOR_RE.search(prov)
        or _UPSTREAM_MESA_ANCHOR_RE.search(prov)
    )
    if not has_anchor:
        errors.append(
            f"{rec.path}: kind='oracle' provenance must cite a concrete "
            "MESA 26.4.1 artifact path, bundle ID, or upstream <pkg>/... anchor"
        )
    code = _read_non_comment_code(
        full_path,
        strip_strings=False,
        strip_test_fn_names=True,
        include_rust_common=True,
    )

    for raw_match in _REPO_ORACLE_PATH_RE.findall(prov):
        cleaned = raw_match.rstrip(".,;:")
        expanded = _expand_brace_paths(cleaned)
        matched_any_in_code = False
        for rel in expanded:
            is_dir_ref = rel.endswith("/")
            rel_no_slash = rel.rstrip("/")
            golden_files_to_check: list[tuple[pathlib.Path, str]] = []
            replay_files_to_check: list[tuple[pathlib.Path, str]] = []
            if "*" in rel_no_slash or "?" in rel_no_slash:
                parts = pathlib.PurePosixPath(rel_no_slash).parts
                split_idx = next(
                    i
                    for i, part in enumerate(parts)
                    if "*" in part or "?" in part
                )
                base_rel = "/".join(parts[:split_idx])
                sub_glob = "/".join(parts[split_idx:])
                base_dir = repo_root / base_rel
                if not base_dir.is_dir():
                    errors.append(
                        f"{rec.path}: cited provenance directory "
                        f"{base_rel!r} does not exist on disk"
                    )
                else:
                    matches = sorted(base_dir.glob(sub_glob))
                    if not matches:
                        errors.append(
                            f"{rec.path}: cited provenance pattern {rel!r} "
                            "matches no files on disk"
                        )
                    else:
                        for m in matches:
                            if rel_no_slash.startswith(
                                "tests/fixtures/golden/"
                            ):
                                golden_files_to_check.append((m, rel))
                            if m.suffix == ".replay":
                                replay_files_to_check.append((m, rel))
            else:
                target = repo_root / rel_no_slash
                if not target.exists():
                    errors.append(
                        f"{rec.path}: cited provenance path {rel!r} "
                        "does not exist on disk"
                    )
                else:
                    if rel_no_slash.startswith("tests/fixtures/golden/"):
                        if target.is_file():
                            golden_files_to_check.append((target, rel))
                        elif target.is_dir() and is_dir_ref:
                            for f in sorted(target.iterdir()):
                                if f.is_file():
                                    golden_files_to_check.append((f, rel))
                    if target.is_file() and target.suffix == ".replay":
                        replay_files_to_check.append((target, rel))
                    elif target.is_dir() and is_dir_ref:
                        for f in sorted(target.iterdir()):
                            if f.is_file() and f.suffix == ".replay":
                                replay_files_to_check.append((f, rel))

            for g_file, g_label in golden_files_to_check:
                g_err = _verify_golden_fixture_origin(g_file, g_label)
                if g_err:
                    errors.append(f"{rec.path}: {g_err}")
            for r_file, r_label in replay_files_to_check:
                r_err = _verify_replay_fixture_origin(r_file, r_label)
                if r_err:
                    errors.append(f"{rec.path}: {r_err}")

            if any(tok in code for tok in _path_tokens_for_code_check(rel)):
                matched_any_in_code = True

        if not matched_any_in_code:
            errors.append(
                f"{rec.path}: non-comment test code does not reference cited "
                f"provenance artifact {cleaned!r}"
            )

    bundle_match = _BUNDLE_ORACLE_ID_RE.search(prov)
    if bundle_match is not None:
        bid = bundle_match.group(0)
        if bid.startswith("mesa-module-hex-v1") and (
            "module_hex" not in code and not _HEX64_RE.search(code)
        ):
            errors.append(
                f"{rec.path}: cites {bid!r} in provenance without referencing "
                "`module_hex` or 64-bit IEEE-754 hex captures in test code"
            )
        elif bid in ("SPYRES_ADIPLS_CAPTURES", "SPYRES_PULSE_TAP_DIR"):
            if bid not in code:
                errors.append(
                    f"{rec.path}: cites {bid!r} in provenance without "
                    f"referencing `{bid}` in test code"
                )
        elif bid.startswith("mesa-replay-v1") and "replay" not in code:
            errors.append(
                f"{rec.path}: cites {bid!r} in provenance without referencing "
                "`replay` in test code"
            )
        elif bid == "mesa-astero-tracks" and "mesa-astero-tracks" not in code:
            errors.append(
                f"{rec.path}: cites {bid!r} in provenance without referencing "
                "`mesa-astero-tracks` in test code"
            )
    elif _MESA_TEST_INPUTS_ANCHOR_RE.search(prov):
        if not any(
            tok in code
            for tok in (
                "mesa_test_inputs",
                "resolve_mesa_test_inputs_dir",
                "require_mesa_test_inputs_dir",
                "evaluate_defaults_parity",
            )
        ):
            errors.append(
                f"{rec.path}: cites `mesa_test_inputs` in provenance without "
                "loading `mesa_test_inputs` in test code"
            )

    if not file_has_oracle_evidence(full_path):
        errors.append(
            f"{rec.path}: kind='oracle' lacks code-level MESA oracle evidence"
        )
    return errors
