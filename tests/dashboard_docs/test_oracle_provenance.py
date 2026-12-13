# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixture tests for the per-routine oracle provenance checks (`#563`).

Each test builds a small repository under ``tmp_path`` with one Rust test
file, one reference and (where needed) a bundle manifest or golden manifest,
then checks that ``_oracle_provenance.evaluate`` passes or fails the claim
on exactly the expected check.
"""

from __future__ import annotations

import hashlib
import pathlib

import pytest

from spyres.testing.inventory import _oracle_provenance as op
from spyres.testing.inventory import taxonomy_types

pytestmark = pytest.mark.invariant

RID = "turb/private/mlt.f90::calc_MLT"
TARGETS = {RID: {"calc_mlt"}}
TEST_REL = "crates/spyres-turb/tests/mlt_oracle_test.rs"
REF_REL = "benchmarks/fortran_mesa/mlt_oracles/mesa_26_4_1_mlt_oracles.tsv"
RECIPE_REL = "benchmarks/fortran_mesa/mlt_oracles/gen_mlt_oracles.f90"
HEADER = "# mesa_version: r26.4.1\n# mesa_git_commit: c8c2026\n"

# A Rust test whose #[test] reaches the target and the reference through a
# helper, with a 0-ULP comparison on that path.
EXACT_RS = """
const DATA: &str = include_str!(
    "../../../benchmarks/fortran_mesa/mlt_oracles/mesa_26_4_1_mlt_oracles.tsv"
);

fn load() -> Vec<u64> {
    DATA.lines().map(|l| u64::from_str_radix(l, 16).unwrap()).collect()
}

#[test]
fn test_calc_mlt_matches_mesa() {
    for want in load() {
        let got = calc_mlt(1.0);
        assert_eq!(got.to_bits(), want);
    }
}
"""


def _write(root: pathlib.Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _repo(
    root: pathlib.Path,
    *,
    code: str = EXACT_RS,
    ref_text: str = HEADER + "3FF0000000000000\n",
    recipe: bool = True,
) -> pathlib.Path:
    _write(root, TEST_REL, code)
    _write(root, REF_REL, ref_text)
    if recipe:
        _write(root, RECIPE_REL, "program gen\nend program gen\n")
    return root


def _entry(**kw: object) -> op.OracleEntry:
    base: dict[str, object] = {
        "reference": REF_REL,
        "precision": "exact",
        "routines": (RID,),
        "recipe": RECIPE_REL,
    }
    base.update(kw)
    return op.OracleEntry(**base)  # type: ignore[arg-type]


def _run(
    root: pathlib.Path, entry: op.OracleEntry, test_rel: str = TEST_REL
) -> op.ClaimResult:
    (res,) = op.evaluate(root, [(test_rel, (entry,))], TARGETS)
    return res


def _checks(res: op.ClaimResult) -> set[str]:
    return {k for k, _ in res.failures}


def test_exact_claim_with_header_recipe_link_scope_and_zero_ulp_counts(
    tmp_path: pathlib.Path,
) -> None:
    """The reference claim passes every check and counts as exact."""
    res = _run(_repo(tmp_path), _entry())
    assert res.failures == ()
    assert op.verified_ids([res]) == ({RID}, set())


def test_missing_or_misplaced_reference_fails_reference(
    tmp_path: pathlib.Path,
) -> None:
    """A missing file and a file outside the reference areas both fail."""
    root = _repo(tmp_path)
    res = _run(root, _entry(reference=REF_REL.replace("mlt_or", "nope_or")))
    assert "reference" in _checks(res)
    _write(root, "notes/mesa_26_4_1_mlt_oracles.tsv", HEADER)
    res = _run(root, _entry(reference="notes/mesa_26_4_1_mlt_oracles.tsv"))
    assert "reference" in _checks(res)


def test_header_only_reference_fails_reference_for_lack_of_data_rows(
    tmp_path: pathlib.Path,
) -> None:
    """A reference holding only its header evidences nothing (#174)."""
    res = _run(_repo(tmp_path, ref_text=HEADER), _entry())
    assert "reference" in _checks(res)
    assert any("no data rows" in msg for _, msg in res.failures)


def test_missing_test_file_fails_scope(tmp_path: pathlib.Path) -> None:
    """A claim whose test file does not exist never counts (#174)."""
    res = _run(_repo(tmp_path), _entry(), test_rel="crates/x/tests/gone.rs")
    assert _checks(res) == {"scope"}
    assert any("does not exist" in msg for _, msg in res.failures)


def test_reference_without_version_header_fails_origin(
    tmp_path: pathlib.Path,
) -> None:
    """A headerless table or a self-generated snapshot is not MESA output."""
    res = _run(_repo(tmp_path, ref_text="3FF0000000000000\n"), _entry())
    assert _checks(res) == {"origin"}
    root = _repo(
        tmp_path, ref_text=HEADER + "# self-generated\n3FF0000000000000\n"
    )
    assert _checks(_run(root, _entry())) == {"origin"}


def test_repository_reference_without_existing_recipe_fails_recipe(
    tmp_path: pathlib.Path,
) -> None:
    """An empty or nonexistent recipe fails the recipe check."""
    root = _repo(tmp_path, recipe=False)
    assert _checks(_run(root, _entry(recipe=""))) == {"recipe"}
    assert _checks(_run(root, _entry())) == {"recipe"}


def test_test_that_never_names_the_reference_fails_linkage_and_scope(
    tmp_path: pathlib.Path,
) -> None:
    """Without the path in code the test cannot read the reference."""
    code = (
        "#[test]\nfn test_calc_mlt() {\n"
        "    assert_eq!(calc_mlt(1.0).to_bits(), 0x3FF0000000000000);\n}\n"
    )
    res = _run(_repo(tmp_path, code=code), _entry())
    assert _checks(res) == {"linkage", "scope"}


def test_embedded_hex_and_decimal_values_must_appear_in_the_reference(
    tmp_path: pathlib.Path,
) -> None:
    """Consts link embedded values: hex as text, decimals as equal floats."""
    code = (
        "const WANT: [u64; 1] = [0x3FF0_0000_0000_0000];\n"
        "#[test]\nfn test_calc_mlt() {\n"
        "    let expected = [1.000_000_000_000_000_0e+00];\n"
        "    assert_eq!(calc_mlt(expected[0]).to_bits(), WANT[0]);\n}\n"
    )
    ref = HEADER + "3FF0000000000000 1.0000000000000000D+00\n"
    root = _repo(tmp_path, code=code, ref_text=ref)
    res = _run(root, _entry(consts=("WANT", "expected")))
    assert res.failures == ()
    _write(root, REF_REL, HEADER + "4000000000000000 2.0D+00\n")
    res = _run(root, _entry(consts=("WANT", "expected")))
    assert _checks(res) == {"consts"}
    assert len(res.failures) == 2
    res = _run(root, _entry(consts=("MISSING",)))
    assert "not found" in res.failures[0][1]


def test_consts_against_a_bundle_member_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    """Embedded values need a committed repository reference."""
    root = _bundle_repo(tmp_path)
    code = (
        "const WANT: [u64; 1] = [0x3FF0000000000000];\n"
        "#[test]\nfn test_calc_mlt() {\n"
        '    let p = stepdump_path("star/a.stepdump");\n'
        "    assert_eq!(calc_mlt(1.0).to_bits(), WANT[0]);\n}\n"
    )
    _write(root, TEST_REL, code)
    entry = _entry(
        reference="mesa_stepdumps:mesa_stepdumps/star/a.stepdump",
        recipe="",
        consts=("WANT",),
    )
    assert _checks(_run(root, entry)) == {"consts"}


def test_target_call_and_reference_read_in_different_tests_fail_scope(
    tmp_path: pathlib.Path,
) -> None:
    """The assertion that uses the data must be on a path that calls it."""
    code = (
        'const DATA: &str = include_str!("mesa_26_4_1_mlt_oracles.tsv");\n'
        "#[test]\nfn test_reads() {\n    assert!(!DATA.is_empty());\n}\n"
        "#[test]\nfn test_calls() {\n"
        "    assert_eq!(calc_mlt(1.0).to_bits(), 0x3FF0000000000000);\n}\n"
    )
    res = _run(_repo(tmp_path, code=code), _entry())
    assert _checks(res) == {"scope"}


def test_unparseable_layout_and_python_tests_fail_scope_closed(
    tmp_path: pathlib.Path,
) -> None:
    """When the layout cannot be decided the routine does not count."""
    broken = EXACT_RS.replace("    }\n}\n", "    }\n", 1)
    res = _run(_repo(tmp_path, code=broken), _entry())
    assert _checks(res) == {"scope"}
    assert "could not be parsed" in res.failures[0][1]
    py_rel = "tests/test_mlt_oracle.py"
    _write(tmp_path, py_rel, "# mesa_26_4_1_mlt_oracles.tsv\n")
    res = _run(tmp_path, _entry(), test_rel=py_rel)
    assert _checks(res) == {"scope"}


def test_upper_case_targets_are_constants_named_not_called(
    tmp_path: pathlib.Path,
) -> None:
    """A routine mapped to a Rust constant is reached by naming it."""
    code = EXACT_RS.replace("calc_mlt(1.0)", "c::PI * 1.0")
    root = _repo(tmp_path, code=code)
    (res,) = op.evaluate(root, [(TEST_REL, (_entry(),))], {RID: {"PI"}})
    assert res.failures == ()


def test_exact_entry_without_zero_ulp_comparison_fails_precision(
    tmp_path: pathlib.Path,
) -> None:
    """A tolerance comparison cannot evidence an exact claim."""
    code = EXACT_RS.replace(
        "assert_eq!(got.to_bits(), want);",
        "assert!((got - f64::from_bits(want)).abs() < 1e-12);",
    )
    root = _repo(tmp_path, code=code)
    assert _checks(_run(root, _entry())) == {"precision"}
    res = _run(root, _entry(precision="print", tolerance="1e-12"))
    assert res.failures == ()
    assert op.verified_ids([res]) == (set(), {RID})


def test_print_entry_needs_a_positive_tolerance(
    tmp_path: pathlib.Path,
) -> None:
    """``print`` without a stated tolerance fails precision."""
    root = _repo(tmp_path)
    for tol in ("", "0", "abc"):
        res = _run(root, _entry(precision="print", tolerance=tol))
        assert _checks(res) == {"precision"}, tol


def _bundle_repo(root: pathlib.Path) -> pathlib.Path:
    _write(
        root,
        op.BUNDLES_REL,
        '[[bundles]]\nname = "mesa_stepdumps"\n'
        'manifest_file = "bundle_hashes/mesa_stepdumps.sha256.tsv"\n'
        '[[bundles]]\nname = "kap_full"\n'
        'manifest_file = "bundle_hashes/kap_full.sha256.tsv"\n',
    )
    _write(
        root,
        "src/spyres/data/bundle_hashes/mesa_stepdumps.sha256.tsv",
        "# sha256\tsize_bytes\trelpath\n"
        "00\t1\tmesa_stepdumps/star/a.stepdump\n",
    )
    _write(
        root,
        "src/spyres/data/bundle_hashes/kap_full.sha256.tsv",
        "# sha256\tsize_bytes\trelpath\n00\t1\tkap/a.data\n",
    )
    return root


def test_bundle_member_must_be_listed_in_a_mesa_origin_manifest(
    tmp_path: pathlib.Path,
) -> None:
    """Listed members pass; unlisted members and other bundles fail."""
    root = _bundle_repo(tmp_path)
    code = EXACT_RS.replace(
        "DATA.lines()", 'read_stepdump("star/a.stepdump").lines()'
    ).replace(
        "../../../benchmarks/fortran_mesa/mlt_oracles/"
        "mesa_26_4_1_mlt_oracles.tsv",
        "unused",
    )
    _write(root, TEST_REL, code)
    ok = _entry(
        reference="mesa_stepdumps:mesa_stepdumps/star/a.stepdump", recipe=""
    )
    assert _run(root, ok).failures == ()
    gone = _entry(
        reference="mesa_stepdumps:mesa_stepdumps/star/b.stepdump", recipe=""
    )
    assert "reference" in _checks(_run(root, gone))
    other = _entry(reference="kap_full:kap/a.data", recipe="")
    assert "reference" in _checks(_run(root, other))


def test_golden_upstream_copy_needs_a_matching_manifest_entry(
    tmp_path: pathlib.Path,
) -> None:
    """A listed verbatim copy needs no recipe; a changed copy fails."""
    rel = "tests/fixtures/golden/turb/test_output.txt"
    code = EXACT_RS.replace(
        "../../../benchmarks/fortran_mesa/mlt_oracles/"
        "mesa_26_4_1_mlt_oracles.tsv",
        "../../../tests/fixtures/golden/turb/test_output.txt",
    )
    root = _repo(tmp_path, code=code)
    _write(root, rel, "vc at 1d5 Lsun    3.9654203785866620D+06\n")
    digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    _write(
        root,
        op.GOLDEN_MANIFEST_REL,
        f'[[files]]\npath = "{rel}"\nupstream = "turb/test/test_output"\n'
        f'sha256 = "{digest}"\n',
    )
    entry = _entry(reference=rel, recipe="")
    assert _run(root, entry).failures == ()
    _write(root, rel, "edited\n")
    assert _checks(_run(root, entry)) == {"origin"}


def test_unlisted_golden_file_is_judged_by_header_and_recipe(
    tmp_path: pathlib.Path,
) -> None:
    """A generated golden file is a repository reference like any other."""
    rel = "tests/fixtures/golden/rsp/lina_26_4_1.tsv"
    code = EXACT_RS.replace(
        "../../../benchmarks/fortran_mesa/mlt_oracles/"
        "mesa_26_4_1_mlt_oracles.tsv",
        "../../../tests/fixtures/golden/rsp/lina_26_4_1.tsv",
    )
    root = _repo(tmp_path, code=code)
    _write(root, rel, "3FF0000000000000\n")
    assert _checks(_run(root, _entry(reference=rel))) == {"origin"}
    _write(root, rel, HEADER + "3FF0000000000000\n")
    assert _run(root, _entry(reference=rel)).failures == ()


def test_summary_lists_routines_failing_only_on_scope_or_precision() -> None:
    """Exact beats print; scope-only failures are reported separately."""
    a, b, c = "m/a.f90::a", "m/b.f90::b", "m/c.f90::c"
    res = [
        op.ClaimResult("t1.rs", "r", a, "exact"),
        op.ClaimResult("t2.rs", "r", a, "print"),
        op.ClaimResult("t1.rs", "r", b, "exact", (("scope", "x"),)),
        op.ClaimResult("t1.rs", "r", c, "exact", (("origin", "x"),)),
    ]
    assert op.verified_ids(res) == ({a}, set())
    s = op.summarize_claims(res)
    assert sorted(s["routines_not_counted"]) == [b, c]
    assert s["not_counted_only_on_scope_or_precision"] == [b]
    assert "| `m/b.f90::b` |" in op.render_report_markdown(res)


def test_structural_errors_name_missing_fields() -> None:
    """Empty reference, unknown precision and empty routines are errors."""
    errs = op.structural_errors(
        "x.rs", op.OracleEntry(reference="", precision="ulp", routines=())
    )
    assert len(errs) == 3
    bad_toml = op.structural_errors(
        "x.rs",
        op.OracleEntry(
            reference=REF_REL,
            precision="exact",
            routines=("m/f.f90::f",),
            recipe="benchmarks/fortran_mesa/not_recipes/bad.toml",
        ),
    )
    assert any("must live under" in err for err in bad_toml)


def _sample_recipe_toml(
    *,
    recipe_id: str = "mlt_oracles",
    kind: str = "driver",
    mesa_version: str = "r26.4.1",
    sdk_version: str = "x86_64-linux-26.6.1",
    math_backend: str = "CRMATH",
    pristine_mesa_safe: bool = True,
    workdir: str = "benchmarks/fortran_mesa/mlt_oracles",
    source: str = "benchmarks/fortran_mesa/mlt_oracles/gen_mlt_oracles.f90",
    command: str = 'make MESA_DIR="${MESA_DIR}" all generate clean',
    outputs: tuple[str, ...] = (REF_REL,),
    bundle_outputs: tuple[str, ...] = (),
) -> str:
    """Return a TOML declarative recipe fixture string."""
    out_items = ", ".join(f'"{item}"' for item in outputs)
    bout_items = ", ".join(f'"{item}"' for item in bundle_outputs)
    safe_s = "true" if pristine_mesa_safe else "false"
    lines = [
        "schema_version = 1",
        "",
        "[recipe]",
        f'id = "{recipe_id}"',
        f'kind = "{kind}"',
        'description = "MLT reference oracle fixture."',
        'modules = ["turb"]',
        f'mesa_version = "{mesa_version}"',
        'mesa_git_commit = "c8c2026"',
    ]
    if sdk_version:
        lines.append(f'sdk_version = "{sdk_version}"')
    if math_backend:
        lines.append(f'math_backend = "{math_backend}"')
    lines.extend(
        [
            f'workdir = "{workdir}"',
            "requires_mesa = true",
            f"pristine_mesa_safe = {safe_s}",
            "deterministic = true",
            f'sources = ["{source}"]',
            f"commands = ['{command}']",
        ]
    )
    if outputs:
        lines.append(f"outputs = [{out_items}]")
    if bundle_outputs:
        lines.append(f"bundle_outputs = [{bout_items}]")
    return "\n".join(lines) + "\n"


def test_live_declarative_recipes_are_valid_and_round_trip() -> None:
    """All committed declarative recipes pass checks and round-trip cleanly."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    assert not op.validate_recipes(repo_root)
    recipes, parse_errs = op.load_recipes(repo_root)
    assert not parse_errs
    assert len(recipes) >= 24
    for recipe in recipes.values():
        re_parsed = op.parse_recipe(op.dump_recipe(recipe))
        assert re_parsed == recipe
    newuoa = op.recipes_for_reference(
        recipes,
        "benchmarks/fortran_mesa/newuoa/mesa_26_4_1_newuoa_bigden.hex",
    )
    assert [r.id for r in newuoa] == ["newuoa"]
    mod_hex = op.recipes_for_reference(
        recipes, "mesa_module_hex:eos/exact_tested_values.tsv"
    )
    assert [r.id for r in mod_hex] == ["module_hex"]
    assert op.main(["--repo-root", str(repo_root), "--check-recipes"]) == 0


def test_declarative_recipe_claim_checks_linkage_and_location(
    tmp_path: pathlib.Path,
) -> None:
    """Declarative recipes must live under recipes/ and cover the ref."""
    root = _repo(tmp_path)
    good_recipe = "benchmarks/fortran_mesa/recipes/mlt_oracles.toml"
    other_recipe = "benchmarks/fortran_mesa/recipes/other_oracles.toml"
    outside_recipe = "benchmarks/fortran_mesa/mlt_oracles/mlt_oracles.toml"
    other_out = "benchmarks/fortran_mesa/mlt_oracles/other.tsv"
    _write(root, good_recipe, _sample_recipe_toml())
    _write(
        root,
        other_recipe,
        _sample_recipe_toml(recipe_id="other_oracles", outputs=(other_out,)),
    )
    _write(root, outside_recipe, _sample_recipe_toml())
    assert not _run(root, _entry(recipe=good_recipe)).failures
    assert _checks(_run(root, _entry(recipe=other_recipe))) == {"recipe"}
    assert _checks(_run(root, _entry(recipe=outside_recipe))) == {"recipe"}


def _invalid_recipe_cases() -> list[tuple[str, str]]:
    """Build invalid declarative recipe fixtures for schema gate tests."""
    leaked = "/" + "tmp/local_build"
    return [
        (
            "missing_src.toml",
            _sample_recipe_toml(
                recipe_id="missing_src",
                source="benchmarks/fortran_mesa/mlt_oracles/absent.f90",
            ),
        ),
        (
            "unsafe.toml",
            _sample_recipe_toml(recipe_id="unsafe", pristine_mesa_safe=False),
        ),
        (
            "bad_ver.toml",
            _sample_recipe_toml(recipe_id="bad_ver", mesa_version="25.1.0"),
        ),
        (
            "bad_kind.toml",
            _sample_recipe_toml(recipe_id="bad_kind", kind="snapshot"),
        ),
        (
            "no_sdk.toml",
            _sample_recipe_toml(recipe_id="no_sdk", sdk_version=""),
        ),
        (
            "no_math.toml",
            _sample_recipe_toml(recipe_id="no_math", math_backend=""),
        ),
        ("wrong_stem.toml", _sample_recipe_toml(recipe_id="other_id")),
        (
            "bad_dir.toml",
            _sample_recipe_toml(
                recipe_id="bad_dir", workdir="benchmarks/fortran_mesa/missing"
            ),
        ),
        (
            "leak.toml",
            _sample_recipe_toml(
                recipe_id="leak", command=f"python3 {leaked}/gen.py"
            ),
        ),
    ]


def test_declarative_recipe_validation_rejects_bad_schema_and_leaks(
    tmp_path: pathlib.Path,
) -> None:
    """Schema, missing sources, unsafe mutation, and path leaks fail."""
    root = _repo(tmp_path)
    for name, body in _invalid_recipe_cases():
        rel = f"benchmarks/fortran_mesa/recipes/{name}"
        _write(root, rel, body)
        recipe = op.parse_recipe(body, source=rel)
        errs = op.validate_recipe(root, rel, recipe, check_outputs_exist=True)
        assert errs, f"{name} unexpectedly validated"
        assert _checks(_run(root, _entry(recipe=rel))) == {"recipe"}


def test_validate_recipes_flags_missing_outputs_and_duplicates(
    tmp_path: pathlib.Path,
) -> None:
    """Registry check rejects absent outputs and colliding output claims."""
    root = _repo(tmp_path)
    rel_a = "benchmarks/fortran_mesa/recipes/mlt_a.toml"
    rel_b = "benchmarks/fortran_mesa/recipes/mlt_b.toml"
    missing = "benchmarks/fortran_mesa/mlt_oracles/not_generated.tsv"
    _write(
        root,
        rel_a,
        _sample_recipe_toml(recipe_id="mlt_a", outputs=(REF_REL, missing)),
    )
    assert any("does not exist" in e for e in op.validate_recipes(root))
    assert not op.validate_recipes(root, check_outputs_exist=False)
    _write(root, rel_a, _sample_recipe_toml(recipe_id="mlt_a"))
    _write(root, rel_b, _sample_recipe_toml(recipe_id="mlt_b"))
    assert any("already claimed" in e for e in op.validate_recipes(root))


def test_bundle_claim_checks_optional_declarative_recipe(
    tmp_path: pathlib.Path,
) -> None:
    """Bundle claims validate optional declarative recipe bundle_outputs."""
    bundle_ref = "mesa_replay:mesa_replay/star/ns_c.replay"
    code = EXACT_RS.replace(
        "../../../benchmarks/fortran_mesa/mlt_oracles/"
        "mesa_26_4_1_mlt_oracles.tsv",
        "mesa_replay/star/ns_c.replay",
    )
    root = _repo(tmp_path, code=code)
    _write(
        root,
        "src/spyres/data/bundles.toml",
        '[[bundles]]\nname = "mesa_replay"\n'
        'manifest_file = "bundle_hashes/mesa_replay.sha256.tsv"\n',
    )
    _write(
        root,
        "src/spyres/data/bundle_hashes/mesa_replay.sha256.tsv",
        "0\t0\tmesa_replay/star/ns_c.replay\n",
    )
    replay_recipe = "benchmarks/fortran_mesa/recipes/replay_capture.toml"
    driver_recipe = "benchmarks/fortran_mesa/recipes/mlt_oracles.toml"
    _write(
        root,
        replay_recipe,
        _sample_recipe_toml(
            recipe_id="replay_capture",
            kind="replay",
            outputs=(),
            bundle_outputs=("mesa_replay:*",),
        ),
    )
    _write(root, driver_recipe, _sample_recipe_toml())
    assert not _run(
        root, _entry(reference=bundle_ref, recipe=replay_recipe)
    ).failures
    assert _checks(
        _run(root, _entry(reference=bundle_ref, recipe=driver_recipe))
    ) == {"recipe"}


def test_taxonomy_oracle_reason_round_trips() -> None:
    """Optional print reason round-trips through taxonomy serialization."""
    entry = op.OracleEntry(
        reference=REF_REL,
        recipe="benchmarks/fortran_mesa/recipes/mlt_oracles.toml",
        precision="print",
        tolerance="1e-10",
        reason="MESA writes 17-digit decimals to stdout.",
        routines=("turb/private/mlt.f90::calc_MLT",),
    )
    tax = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path=TEST_REL,
                language="rust",
                module="turb",
                kind="oracle",
                provenance=REF_REL,
                oracles=(entry,),
            ),
        ),
    )
    rendered = taxonomy_types.dump_test_taxonomy(tax)
    assert 'reason = "MESA writes 17-digit decimals to stdout."' in rendered
    parsed = op.parse_oracles(
        {
            "oracles": [
                {
                    "reference": REF_REL,
                    "recipe": entry.recipe,
                    "precision": "print",
                    "tolerance": "1e-10",
                    "reason": entry.reason,
                    "routines": ["turb/private/mlt.f90::calc_MLT"],
                }
            ]
        }
    )
    assert parsed == (entry,)


def test_parse_oracles_rejects_unknown_keys() -> None:
    """Unknown keys inside ``[[tests.oracles]]`` raise ValueError."""
    with pytest.raises(ValueError, match="unsupported key"):
        op.parse_oracles(
            {"oracles": [{"reference": REF_REL, "recipes": "typo"}]}
        )


def _sample_probes_toml() -> str:
    """Return a valid ``probes.toml`` manifest fixture covering all modes."""
    return "\n".join(
        [
            "version = 1",
            'marker = "SPYRES_REPLAY"',
            'context = "site:i id:i model:i solver_iter:i k:i"',
            'key_fields = ["site", "model", "solver_iter", "k"]',
            "max_line_len = 65536",
            "",
            "[[probes]]",
            'family = "EOS_KAP"',
            'kind = "kernel"',
            "rank = 1",
            'key_fields = ["site", "model", "solver_iter", "k"]',
            'schema = "site:i id:i model:i solver_iter:i k:i '
            'idx:iv xa:sv out_res:v out_jac:v"',
            "[probes.config]",
            'fields = [{ name = "use_skye", type = "l" }, '
            '{ name = "eos_ctrl", type = "r", count = 10 }]',
            "[probes.element_labels.res]",
            'kind = "named"',
            'names = ["lnPgas", "lnE"]',
            "[probes.element_labels.jac]",
            'kind = "grouped"',
            'groups = ["lnPgas", "lnE"]',
            'group_label = "species"',
            "[probes.fortran]",
            'file = "micro.f90"',
            'subroutine = "fm_replay_eos_kap"',
            'call_mode = "explicit"',
            "sites = [{ id = 1 }]",
            "",
            "[[probes]]",
            'family = "GETR"',
            'kind = "compare_only"',
            "rank = 0",
            'key_fields = ["site", "model", "solver_iter", "k"]',
            'schema = "site:i id:i model:i solver_iter:i k:i out_ierr:i"',
            "[probes.fortran]",
            'file = "turb_support.f90"',
            'subroutine = "fm_replay_getr"',
            'call_mode = "wrapper"',
            "sites = [{ id = 2 }]",
            "",
        ]
    )


def test_probe_manifest_accepts_valid_specs() -> None:
    """Valid ``probes.toml`` manifests validate with zero errors."""
    families, errs = op.validate_probe_manifest(
        _sample_probes_toml(), source=op.DEFAULT_PROBE_MANIFEST_REL
    )
    assert not errs
    assert families == frozenset({"EOS_KAP", "GETR"})


def _invalid_probe_manifests() -> list[tuple[str, str]]:
    """Build invalid ``probes.toml`` snippets with expected error hints."""
    base = _sample_probes_toml()
    leaked = "/" + "tmp/local_replay"
    return [
        ("unsupported field type", base.replace("idx:iv", "idx:zz")),
        (
            "duplicate family",
            base.replace('family = "GETR"', 'family = "EOS_KAP"'),
        ),
        ("invalid call_mode", base.replace('"explicit"', '"inline"')),
        ("invalid kind", base.replace('kind = "kernel"', 'kind = "caller"')),
        ("rank", base.replace("rank = 0", "rank = -1")),
        ("missing from schema", base.replace('"solver_iter"', '"missing_key"')),
        ("invalid config type", base.replace('type = "l"', 'type = "zz"')),
        ("invalid kind", base.replace('kind = "named"', 'kind = "flat"')),
        (
            "forbidden machine-path",
            base.replace('marker = "SPYRES_REPLAY"', f'marker = "{leaked}"'),
        ),
    ]


def test_probe_manifest_rejects_invalid_specs_and_leaks() -> None:
    """Bad types, duplicates, bad call modes, and path leaks fail."""
    for expected_msg, body in _invalid_probe_manifests():
        _, errs = op.validate_probe_manifest(body, source="probes.toml")
        assert any(expected_msg in e for e in errs), (
            f"expected {expected_msg!r} in {errs}"
        )


def _seed_replay_probe_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a minimal repo with a replay recipe and ``probes.toml``."""
    root = _repo(tmp_path)
    _write(root, op.DEFAULT_PROBE_MANIFEST_REL, _sample_probes_toml())
    replay_body = (
        _sample_recipe_toml(
            recipe_id="replay_ok",
            kind="replay",
            outputs=(),
            bundle_outputs=("mesa_replay:*",),
        )
        + f'probe_manifest = "{op.DEFAULT_PROBE_MANIFEST_REL}"\n'
        + 'probe_families = ["EOS_KAP", "GETR"]\n'
    )
    _write(root, "benchmarks/fortran_mesa/recipes/replay_ok.toml", replay_body)
    return root


def test_recipe_probe_manifest_linkage_and_auto_gate(
    tmp_path: pathlib.Path,
) -> None:
    """Replay recipes validate ``probe_manifest`` and ``probe_families``."""
    root = _seed_replay_probe_repo(tmp_path)
    ok_rel = "benchmarks/fortran_mesa/recipes/replay_ok.toml"
    ok_recipe = op.parse_recipe((root / ok_rel).read_text(encoding="utf-8"))
    assert op.parse_recipe(op.dump_recipe(ok_recipe)) == ok_recipe
    assert not op.validate_recipe(root, ok_rel, ok_recipe)
    assert not op.validate_recipes(root, check_outputs_exist=False)

    bad_fam = ok_recipe.probe_manifest
    bad_fam_body = (
        _sample_recipe_toml(
            recipe_id="bad_fam",
            kind="replay",
            outputs=(),
            bundle_outputs=("mesa_replay:*",),
        )
        + f'probe_manifest = "{bad_fam}"\n'
        + 'probe_families = ["NO_SUCH_FAMILY"]\n'
    )
    bad_rel = "benchmarks/fortran_mesa/recipes/bad_fam.toml"
    assert any(
        "NO_SUCH_FAMILY" in e
        for e in op.validate_recipe(
            root, bad_rel, op.parse_recipe(bad_fam_body)
        )
    )

    non_replay = _sample_recipe_toml(recipe_id="mlt_probe") + (
        f'probe_manifest = "{bad_fam}"\n'
    )
    assert any(
        "require kind='replay'" in e
        for e in op.validate_recipe(
            root,
            "benchmarks/fortran_mesa/recipes/mlt_probe.toml",
            op.parse_recipe(non_replay),
        )
    )

    _write(
        root,
        op.DEFAULT_PROBE_MANIFEST_REL,
        _sample_probes_toml().replace(
            'call_mode = "wrapper"', 'call_mode = "bad"'
        ),
    )
    assert any(
        "invalid call_mode" in e
        for e in op.validate_recipes(root, check_outputs_exist=False)
    )
