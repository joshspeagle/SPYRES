// SPDX-License-Identifier: GPL-3.0-or-later
//! Malformed `probes.toml` manifests and `CONFIG <FAMILY>` lines fail with
//! the error each documented rule of `spyres_replay::spec` names, and the
//! documented role and label rules hold on valid input (`#2245`).

#![forbid(unsafe_code)]

use spyres_replay::record::FieldType;
use spyres_replay::spec::{
    ConfigFieldSpec, ConfigSpec, ElementLabels, FamilyKind, FieldRole,
    ProbeManifest,
};

const OK_FIELDS: &str = r#"
fields = [
  { name = "site", type = "i" },
  { name = "model", type = "i" },
  { name = "solver_iter", type = "i" },
  { name = "k", type = "i" },
  { name = "x", type = "r" },
  { name = "out_y", type = "r" },
]
"#;

fn probe(body: &str) -> String {
    format!("[[probes]]\n{body}\n")
}

fn err_of(src: &str) -> String {
    match ProbeManifest::from_toml_str(src) {
        Ok(_) => panic!("manifest must be rejected:\n{src}"),
        Err(e) => e.0,
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn probe_manifest_rejects_each_malformed_entry_with_its_error() {
    let fam = "family = \"F\"\n";
    let cases: Vec<(&str, String, &str)> = vec![
        ("version zero", "version = 0\n".into(), "must be positive"),
        ("version string", "version = \"1\"\n".into(), "version"),
        ("marker int", "marker = 3\n".into(), "marker"),
        ("probes not array", "probes = 1\n".into(), "probes"),
        ("missing family", probe(OK_FIELDS), "missing `family`"),
        (
            "unknown kind",
            probe(&format!("{fam}kind = \"bogus\"\n{OK_FIELDS}")),
            "unknown family kind",
        ),
        (
            "rank out of range",
            probe(&format!("{fam}rank = 300\n{OK_FIELDS}")),
            "out of 0..=255",
        ),
        (
            "enabled not bool",
            probe(&format!("{fam}enabled = 1\n{OK_FIELDS}")),
            "F.enabled",
        ),
        ("no schema or fields", probe(fam), "requires either"),
        (
            "field without name",
            probe(&format!("{fam}fields = [ {{ type = \"i\" }} ]\n")),
            "missing `name`",
        ),
        (
            "field without type",
            probe(&format!("{fam}fields = [ {{ name = \"a\" }} ]\n")),
            "missing `type`",
        ),
        (
            "unknown field role",
            probe(&format!(
                "{fam}key_fields = []\n\
                 fields = [ {{ name = \"a\", type = \"i\", role = \"z\" }} ]\n"
            )),
            "unknown field role",
        ),
        (
            "key field absent from fields",
            probe(&format!(
                "{fam}fields = [ {{ name = \"a\", type = \"i\" }} ]\n"
            )),
            "absent from fields",
        ),
        (
            "key field absent from schema",
            probe(&format!("{fam}schema = \"a:i\"\n")),
            "absent from schema",
        ),
        (
            "output absent from schema",
            probe(&format!(
                "{fam}key_fields = [\"a\"]\noutputs = [\"b\"]\n\
                 schema = \"a:i\"\n"
            )),
            "output `b` absent from schema",
        ),
        (
            "element_labels missing kind",
            probe(&format!("{fam}{OK_FIELDS}element_labels = {{ x = {{}} }}\n")),
            "missing `kind`",
        ),
        (
            "element_labels unknown kind",
            probe(&format!(
                "{fam}{OK_FIELDS}element_labels = {{ x = {{ kind = \"q\" }} }}\n"
            )),
            "unknown element_labels kind",
        ),
        (
            "named labels without names",
            probe(&format!(
                "{fam}{OK_FIELDS}element_labels = {{ x = {{ kind = \"named\" }} }}\n"
            )),
            "missing `names`",
        ),
        (
            "grouped labels without groups",
            probe(&format!(
                "{fam}{OK_FIELDS}\
                 element_labels = {{ x = {{ kind = \"grouped\" }} }}\n"
            )),
            "missing `groups`",
        ),
        (
            "config field count zero",
            probe(&format!(
                "{fam}{OK_FIELDS}config = {{ fields = [ \
                 {{ name = \"c\", type = \"i\", count = 0 }} ] }}\n"
            )),
            "count must be positive",
        ),
        (
            "config field without name",
            probe(&format!(
                "{fam}{OK_FIELDS}config = {{ fields = [ {{ type = \"i\" }} ] }}\n"
            )),
            "missing `name`",
        ),
        (
            "config field without type",
            probe(&format!(
                "{fam}{OK_FIELDS}config = {{ fields = [ {{ name = \"c\" }} ] }}\n"
            )),
            "missing `type`",
        ),
        (
            "duplicate family",
            format!(
                "{}{}",
                probe(&format!("{fam}{OK_FIELDS}")),
                probe(&format!("{fam}{OK_FIELDS}"))
            ),
            "duplicate family",
        ),
    ];
    for (what, src, needle) in &cases {
        let e = err_of(src);
        assert!(e.contains(needle), "{what}: `{e}` lacks `{needle}`");
    }
}

#[test]
fn probe_manifest_applies_documented_roles_labels_and_disabled_skip() {
    let src = format!(
        "version = 2\nmarker = \"M\"\n{}{}",
        probe(&format!(
            "family = \"F\"\nkind = \"compare_only\"\n{OK_FIELDS}\
             element_labels = {{ x = [\"a\", \"b\"], y = {{ kind = \
             \"grouped\", groups = [\"g1\", \"g2\"], group_label = \"sp\" }} \
             }}\nconfig = {{ fields = [ {{ name = \"c\", type = \"l\", \
             count = 2 }}, {{ name = \"d\", type = \"s\" }} ] }}\n"
        )),
        probe(&format!("family = \"G\"\nenabled = false\n{OK_FIELDS}")),
    );
    let m = ProbeManifest::from_toml_str(&src).expect("valid manifest");
    assert_eq!(m.version, 2);
    assert_eq!(m.marker, "M");
    assert!(m.get("G").is_none(), "a disabled family is skipped");
    let f = m.get("F").expect("family F");
    assert_eq!(f.kind, FamilyKind::CompareOnly);
    assert_eq!(f.rank, 0, "compare_only families default to rank 0");
    let role =
        |n: &str| f.fields.iter().find(|s| s.name == n).expect("field").role;
    assert_eq!(role("site"), FieldRole::Key);
    assert_eq!(role("x"), FieldRole::Input);
    assert_eq!(role("out_y"), FieldRole::Output);
    assert_eq!(f.input_fields().count(), 1);
    assert_eq!(f.output_fields().count(), 1);
    assert_eq!(f.key_field_refs(), ["site", "model", "solver_iter", "k"]);

    // Named labels, falling back to 1-based indices past the end.
    assert_eq!(f.element_name("x", 1), "x(b)");
    assert_eq!(f.element_name("x", 2), "x(3)");
    // Grouped labels cycle the inner axis; the `out_` prefix is kept.
    assert_eq!(f.element_name("out_y", 3), "out_y(g2, sp 2)");
    // Unlabelled fields use 1-based indices.
    assert_eq!(f.element_name("z", 0), "z(1)");

    let cfg = f.config.as_ref().expect("config spec");
    assert_eq!(
        cfg.expected_names().into_iter().collect::<Vec<_>>(),
        ["c(1)", "c(2)", "d"]
    );
    assert_eq!(cfg.field_type("c(2)"), Some(FieldType::Logical));
    assert_eq!(cfg.field_type("d"), Some(FieldType::Str));
    assert_eq!(cfg.field_type("e"), None);

    assert_eq!(FamilyKind::Kernel.as_str(), "kernel");
    assert_eq!(FamilyKind::CompareOnly.as_str(), "compare_only");
    assert_eq!(FieldRole::parse("input").expect("role"), FieldRole::Input);
    assert_eq!(ElementLabels::default(), ElementLabels::Indexed);
    assert_eq!(ProbeManifest::default(), ProbeManifest::new());
}

#[test]
fn config_line_tokens_are_validated_against_the_declared_spec() {
    let spec = ConfigSpec {
        fields: vec![
            ConfigFieldSpec {
                name: "n".into(),
                ty: FieldType::Int,
                count: None,
            },
            ConfigFieldSpec {
                name: "flag".into(),
                ty: FieldType::Logical,
                count: Some(2),
            },
            ConfigFieldSpec {
                name: "s".into(),
                ty: FieldType::Str,
                count: None,
            },
            ConfigFieldSpec {
                name: "r".into(),
                ty: FieldType::Real,
                count: None,
            },
        ],
    };
    let ok = [
        "n=3",
        "flag(1)=T",
        "flag(2)=F",
        "s='a~b~'",
        "r=3FF8000000000000",
    ];
    let m = spec
        .parse_tokens("FAM", ok.into_iter())
        .expect("valid line");
    assert_eq!(m.family(), "FAM");
    assert_eq!(m.entries().len(), 5);
    assert_eq!(m.int("n").expect("n"), 3);
    assert!(m.logical("flag(1)").expect("flag"));
    assert!(!m.logical("flag(2)").expect("flag"));
    // `~` encodes a blank and the value is trimmed.
    assert_eq!(m.string("s").expect("s"), "a b");
    assert_eq!(m.real("r").expect("r").to_bits(), 1.5_f64.to_bits());
    assert!(m
        .raw("absent")
        .unwrap_err()
        .0
        .contains("no control `absent`"));
    let u = m.unsupported("n", "3", "why");
    assert!(u.0.contains("CONFIG FAM: n = 3 is not replayable: why"));

    let bad = |toks: &[&str], needle: &str| {
        let e = spec
            .parse_tokens("FAM", toks.iter().copied())
            .expect_err("line must be rejected")
            .0;
        assert!(e.contains(needle), "{toks:?}: `{e}` lacks `{needle}`");
    };
    let mut toks = ok.to_vec();
    toks[0] = "n";
    bad(&toks, "lacks `=`");
    let mut dup = ok.to_vec();
    dup.push("n=4");
    bad(&dup, "given twice");
    let mut extra = ok.to_vec();
    extra.push("q=1");
    bad(&extra, "unknown control `q`");
    bad(&ok[1..], "no control `n`");
    for (i, tok, needle) in [
        (0, "n=x", "n=`x`"),
        (1, "flag(1)=Y", "is not T or F"),
        (3, "s=ab", "not quoted"),
        (4, "r=zz", "r=`zz`"),
    ] {
        let mut t = ok.to_vec();
        t[i] = tok;
        bad(&t, needle);
    }

    // With no declared fields any `name=value` pair is accepted as is.
    let free = ConfigSpec::default()
        .parse_tokens("FAM", ["a=1", "b=x"].into_iter())
        .expect("free-form line");
    assert_eq!(free.entries().len(), 2);
}
