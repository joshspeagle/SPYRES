// SPDX-License-Identifier: GPL-3.0-or-later
//! Self-consistency tests of the record/replay pipeline (`#552`).
//!
//! These tests check the capture format and the comparison machinery, not
//! agreement with MESA: the "captured" outputs are produced here by the
//! `SPYRES` kernels themselves (a regression snapshot of the pipeline, not
//! a reference). Agreement with MESA is measured by replaying real captures
//! from the overlay in `benchmarks/fortran_mesa/replay/`.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::unreadable_literal)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;

use spyres_replay::record::{
    encode_sparse_vec, CaptureWriter, FieldType, MesaAd, Schema, Value,
    STAR_AD_LANES,
};
use spyres_replay::registry::ReplayRegistry;
use spyres_replay::spec::{
    ConfigFieldSpec, ConfigSpec, ElementLabels, FamilyKind, FamilySpec,
    ProbeManifest,
};
use spyres_replay::turb::{MLT_SCHEMA, TDC_SCHEMA};
use spyres_turb::{
    set_mlt, set_tdc, MltInputs, MltOption, MltParams, TdcInputs, TdcParams,
};

/// Encodes a real as the overlay does (`Z16.16`).
fn r(x: f64) -> String {
    format!("{:016X}", x.to_bits())
}

/// Encodes an auto-diff value as the overlay does: the value, then every
/// lane whose bit pattern is not `+0.0`.
fn a(x: &MesaAd) -> String {
    let mut s = r(x.val);
    for (i, d) in x.d1.iter().enumerate() {
        if d.to_bits() != 0 {
            write!(s, "/{}:{}", i + 1, r(*d)).unwrap();
        }
    }
    s
}

/// A value with partials in the given 1-based MESA lanes.
fn ad(val: f64, lanes: &[(usize, f64)]) -> MesaAd {
    let mut d1 = [0.0; STAR_AD_LANES];
    for &(lane, d) in lanes {
        d1[lane - 1] = d;
    }
    MesaAd::new(val, d1)
}

/// Thermodynamic face values of a convective envelope cell, synthetic
/// (rounded from the scale of a 1 Msun model), with partials in the
/// `lnd`/`lnT` lanes of cells `k-1` and `k` and in `lnR_00` and `L_00`.
fn tdc_case() -> (TdcParams, TdcInputs<MesaAd>) {
    let th = |v: f64| {
        ad(
            v,
            &[(1, 0.1 * v), (2, 0.2 * v), (4, -0.3 * v), (5, 0.4 * v)],
        )
    };
    let params = TdcParams {
        conv_vel_start: 9.5e3,
        mixing_length_alpha: 1.6,
        tdc_alpha_d: 1.0,
        tdc_alpha_r: 0.0,
        tdc_alpha_pt: 0.0,
        tdc_alpha_c: 1.0,
        tdc_alpha_s: 1.0,
        dt: 1.4e13,
        cgrav: 6.6743e-8,
        m: 1.99e33,
        scale: 2.8e33,
        max_conv_vel: 1.0e99,
        include_mlt_corr_to_tdc: true,
        use_tdc_enthalpy_flux_limiter: false,
    };
    let rr = ad(6.2e10, &[(11, 6.2e10)]);
    let inp = TdcInputs {
        chi_t: th(1.05),
        chi_rho: th(0.98),
        gradr: ad(223.5, &[(1, 1.0), (5, -2.0), (17, 1.0e-31)]),
        r: rr,
        p: th(4.0e11),
        t: ad(3.05e5, &[(4, 1.5e5), (5, 1.5e5)]),
        rho: ad(1.0e-2, &[(1, 5.0e-3), (2, 5.0e-3)]),
        dv: ad(1.68, &[(1, -50.0), (2, -50.0)]),
        cp: th(3.6e8),
        opacity: th(860.0),
        scale_height: th(1.15e9),
        gradl: th(0.388),
        grada: th(0.388),
        eq_div_w: MesaAd::constant(0.0),
        grav: MesaAd::constant(6.6743e-8 * 1.99e33) / (rr * rr),
        energy: th(7.3e13),
    };
    (params, inp)
}

fn tdc_line(params: &TdcParams, inp: &TdcInputs<MesaAd>) -> String {
    let out = set_tdc(params, inp).expect("synthetic TDC call converges");
    let o = out.output;
    let b = |x: bool| if x { "T" } else { "F" };
    [
        "TDC 1 1 2 1 400 0".to_string(),
        r(params.conv_vel_start),
        r(params.mixing_length_alpha),
        r(params.tdc_alpha_d),
        r(params.tdc_alpha_r),
        r(params.tdc_alpha_pt),
        r(params.dt),
        r(params.cgrav),
        r(params.m),
        r(params.scale),
        a(&inp.chi_t),
        a(&inp.chi_rho),
        a(&inp.gradr),
        a(&inp.r),
        a(&inp.p),
        a(&inp.t),
        a(&inp.rho),
        a(&inp.dv),
        a(&inp.cp),
        a(&inp.opacity),
        a(&inp.scale_height),
        a(&inp.gradl),
        a(&inp.grada),
        r(params.max_conv_vel),
        a(&inp.eq_div_w),
        a(&inp.grav),
        b(params.include_mlt_corr_to_tdc).to_string(),
        r(params.tdc_alpha_c),
        r(params.tdc_alpha_s),
        b(params.use_tdc_enthalpy_flux_limiter).to_string(),
        a(&inp.energy),
        (o.mixing_type as i64).to_string(),
        a(&o.conv_vel),
        a(&o.d),
        a(&o.y_face),
        a(&o.grad_t),
        out.num_iters.to_string(),
        "0".to_string(),
    ]
    .join(" ")
}

fn mlt_line() -> String {
    let (_, t) = tdc_case();
    let params = MltParams {
        option: MltOption::Cox,
        mixing_length_alpha: 1.6,
        henyey_nu: 8.0,
        henyey_y: 1.0 / 3.0,
        max_conv_vel: 1.0e99,
    };
    let inp = MltInputs {
        chi_t: t.chi_t,
        chi_rho: t.chi_rho,
        cp: t.cp,
        grav: t.grav,
        lambda: MesaAd::constant(1.6) * t.scale_height,
        rho: t.rho,
        p: t.p,
        t: t.t,
        opacity: t.opacity,
        gradr: t.gradr,
        grada: t.grada,
        gradl: t.gradl,
    };
    let o = set_mlt(&params, &inp).expect("synthetic MLT call");
    [
        "MLT 3 1 2 1 400 Cox".to_string(),
        r(params.mixing_length_alpha),
        r(params.henyey_nu),
        r(params.henyey_y),
        a(&inp.chi_t),
        a(&inp.chi_rho),
        a(&inp.cp),
        a(&inp.grav),
        a(&inp.lambda),
        a(&inp.rho),
        a(&inp.p),
        a(&inp.t),
        a(&inp.opacity),
        a(&inp.gradr),
        a(&inp.grada),
        a(&inp.gradl),
        r(params.max_conv_vel),
        a(&o.gamma),
        a(&o.grad_t),
        a(&o.y_face),
        a(&o.conv_vel),
        a(&o.d),
        (o.mixing_type as i64).to_string(),
        "0".to_string(),
    ]
    .join(" ")
}

fn capture(records: &[String]) -> String {
    let mut s = String::from("# case: synthetic\nRUN\n");
    writeln!(s, "SCHEMA TDC {TDC_SCHEMA}").unwrap();
    writeln!(s, "SCHEMA MLT {MLT_SCHEMA}").unwrap();
    for rec in records {
        s.push_str(rec);
        s.push('\n');
    }
    s
}

/// Flips the lowest bit of the value of field number `field` (0-based,
/// counting the family tag) of a record line.
fn flip_value_bit(line: &str, field: usize) -> String {
    let mut toks: Vec<String> =
        line.split(' ').map(ToString::to_string).collect();
    let (val, rest) = toks[field]
        .split_once('/')
        .map_or((toks[field].clone(), String::new()), |(v, r)| {
            (v.to_string(), format!("/{r}"))
        });
    let bits = u64::from_str_radix(&val, 16).unwrap() ^ 1;
    toks[field] = format!("{bits:016X}{rest}");
    toks.join(" ")
}

#[test]
fn self_generated_tdc_and_mlt_records_replay_identically() {
    let (params, inp) = tdc_case();
    let text = capture(&[tdc_line(&params, &inp), mlt_line()]);
    let summary = spyres_replay::replay(Cursor::new(text)).unwrap();
    assert_eq!(summary.families["TDC"].calls, 1);
    assert_eq!(summary.families["MLT"].calls, 1);
    assert!(summary.all_identical());
    assert_eq!(summary.header, vec!["case: synthetic".to_string()]);
}

#[test]
fn one_ulp_change_in_a_captured_output_is_reported_with_field_and_bits() {
    let (params, inp) = tdc_case();
    let line = tdc_line(&params, &inp);
    // Token 0 of a record line is the family tag.
    let schema: Vec<&str> = TDC_SCHEMA.split_whitespace().collect();
    let field = 1 + schema.iter().position(|f| *f == "out_gradT:a").unwrap();
    let text = capture(&[flip_value_bit(&line, field)]);
    let summary = spyres_replay::replay(Cursor::new(text)).unwrap();
    let tdc = &summary.families["TDC"];
    assert_eq!((tdc.calls, tdc.identical), (1, 0));
    let (ctx, diff) = tdc.first.as_ref().unwrap();
    assert!(ctx.contains("model=2 solver_iter=1 k=400"), "{ctx}");
    assert_eq!(diff.mismatches.len(), 1);
    let m = &diff.mismatches[0];
    assert_eq!((m.field.as_str(), m.lane), ("gradT", None));
    assert_eq!(m.mesa.to_bits() ^ m.spyres.to_bits(), 1);
}

#[test]
fn capture_whose_schema_differs_from_the_tool_is_rejected() {
    let (params, inp) = tdc_case();
    let text = capture(&[tdc_line(&params, &inp)])
        .replace("out_ierr:i\nSCHEMA MLT", "out_ierr:r\nSCHEMA MLT");
    let err = spyres_replay::replay(Cursor::new(text)).unwrap_err();
    assert!(err.0.contains("TDC schema"), "{err}");
}

#[test]
fn record_of_a_family_without_replay_is_rejected() {
    let text = "RUN\nSCHEMA NO_REPLAY k:i\nNO_REPLAY 1\n";
    let err = spyres_replay::replay(Cursor::new(text)).unwrap_err();
    assert!(
        err.0.contains("no replay for record family `NO_REPLAY`"),
        "{err}"
    );
}

#[test]
fn negative_zero_partial_is_kept_and_distinguished_from_positive_zero() {
    let neg = ad(1.0, &[(7, -0.0)]);
    assert_eq!(a(&neg), "3FF0000000000000/7:8000000000000000");
    let mut diff = spyres_replay::compare::CallDiff::default();
    diff.ad("x", &neg, &ad(1.0, &[]));
    assert_eq!(diff.mismatches.len(), 1);
    assert_eq!(diff.mismatches[0].lane, Some(7));
}

#[test]
fn probes_toml_matches_builtin_manifest() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/replay/probes.toml");
    let from_toml = ProbeManifest::from_file(&path).unwrap();
    let builtin = ProbeManifest::builtin();

    assert_eq!(from_toml.version, builtin.version);
    assert_eq!(from_toml.marker, builtin.marker);
    assert_eq!(from_toml.default_key_fields, builtin.default_key_fields);
    assert_eq!(from_toml.families.len(), builtin.families.len());

    for (name, b_spec) in &builtin.families {
        let t_spec = from_toml
            .get(name)
            .unwrap_or_else(|| panic!("probes.toml missing `{name}`"));
        assert_eq!(t_spec.kind, b_spec.kind, "{name}.kind");
        assert_eq!(t_spec.rank, b_spec.rank, "{name}.rank");
        assert_eq!(t_spec.key_fields, b_spec.key_fields, "{name}.key_fields");
        assert_eq!(t_spec.fields, b_spec.fields, "{name}.fields");
        assert_eq!(t_spec.schema, b_spec.schema, "{name}.schema");
        assert_eq!(
            t_spec.element_labels, b_spec.element_labels,
            "{name}.element_labels"
        );
        match (&t_spec.config, &b_spec.config) {
            (Some(t_cfg), Some(b_cfg)) => {
                assert_eq!(
                    t_cfg.expected_names(),
                    b_cfg.expected_names(),
                    "{name}.config.expected_names"
                );
                assert_eq!(
                    t_cfg.fields.len(),
                    b_cfg.fields.len(),
                    "{name}.config.fields.len"
                );
            }
            (None, None) => {}
            _ => panic!("{name}.config presence differs"),
        }
    }
}

#[test]
fn sparse_vec_negative_zero_is_preserved_across_roundtrip() {
    let encoded = encode_sparse_vec(&[0.0, -0.0, 1.0]);
    assert_eq!(encoded, "3:2:8000000000000000,3:3FF0000000000000");

    let capture_text = format!(
        "RUN\nSCHEMA SV site:i model:i solver_iter:i k:i x:sv\n\
         SV 1 1 0 1 {encoded}\n"
    );
    let mut reader =
        spyres_replay::record::CaptureReader::new(Cursor::new(capture_text));
    let rec = reader.next_record().unwrap().unwrap();
    let (len, entries) = rec.sparse_vec("x").unwrap();
    assert_eq!(len, 3);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, 2);
    assert_eq!(entries[0].1.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(entries[1], (3, 1.0));

    let mut diff = spyres_replay::compare::CallDiff::default();
    diff.sparse_vec("x", (len, entries), (3, &[(3, 1.0)]), |f, i| {
        format!("{f}({})", i + 1)
    });
    assert_eq!(diff.mismatches.len(), 1);
    assert_eq!(diff.mismatches[0].field, "x(2)");
    assert_eq!(diff.mismatches[0].mesa.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(diff.mismatches[0].spyres.to_bits(), 0.0_f64.to_bits());
}

fn kap_spec_and_capture() -> (FamilySpec, Vec<u8>) {
    let schema_str = "site:i id:i model:i solver_iter:i k:i chem_id:iv xa:sv \
                      logRho:r out_kap:r out_jac:sv out_ierr:i";
    let mut spec = FamilySpec::from_schema_str(
        "KAP",
        FamilyKind::Kernel,
        1,
        schema_str,
        vec![
            "site".into(),
            "model".into(),
            "solver_iter".into(),
            "k".into(),
        ],
        None,
    )
    .unwrap();
    spec.element_labels.insert(
        "jac".into(),
        ElementLabels::Named(vec![
            "species_a".into(),
            "species_b".into(),
            "species_c".into(),
        ]),
    );
    spec.config = Some(ConfigSpec {
        fields: vec![
            ConfigFieldSpec {
                name: "zbase".into(),
                ty: FieldType::Real,
                count: None,
            },
            ConfigFieldSpec {
                name: "kap_ctrl".into(),
                ty: FieldType::Logical,
                count: Some(2),
            },
        ],
    });

    let schema = Schema::parse(schema_str.split_whitespace()).unwrap();
    let mut buf = Vec::new();
    let mut writer = CaptureWriter::new(&mut buf);
    writer
        .write_header("synthetic KAP declarative test")
        .unwrap();
    writer.write_run().unwrap();
    writer.write_schema("KAP", &schema).unwrap();
    let zbits = format!("{:016X}", 0.02_f64.to_bits());
    writer
        .write_config(
            "KAP",
            &[
                ("zbase", &zbits),
                ("kap_ctrl(1)", "T"),
                ("kap_ctrl(2)", "F"),
            ],
        )
        .unwrap();

    let chem = Value::IntVec(vec![1, 4, 12]);
    let xa = Value::SparseVec {
        len: 3,
        entries: vec![(1, 0.7), (3, 0.02)],
    };
    let jac_ok = Value::SparseVec {
        len: 3,
        entries: vec![(2, 1.5)],
    };
    let jac_bad = Value::SparseVec {
        len: 3,
        entries: vec![(2, f64::from_bits(1.5_f64.to_bits() ^ 1))],
    };
    for (k, jac) in [(5, &jac_ok), (6, &jac_bad)] {
        writer
            .write_record(
                "KAP",
                &[
                    ("site", &Value::Int(10)),
                    ("id", &Value::Int(1)),
                    ("model", &Value::Int(1)),
                    ("solver_iter", &Value::Int(0)),
                    ("k", &Value::Int(k)),
                    ("chem_id", &chem),
                    ("xa", &xa),
                    ("logRho", &Value::Real(-3.0)),
                    ("out_kap", &Value::Real(4.2)),
                    ("out_jac", jac),
                    ("out_ierr", &Value::Int(0)),
                ],
            )
            .unwrap();
    }
    let _ = writer.into_inner().unwrap();
    (spec, buf)
}

#[test]
fn declarative_kap_kernel_roundtrips_config_int_vec_and_sparse_vec() {
    let (spec, buf) = kap_spec_and_capture();

    let mut reg = ReplayRegistry::builtin();
    reg.register_declarative_kernel(spec, |rec| {
        assert_eq!(rec.int_vec("chem_id")?, &[1, 4, 12]);
        let (_, entries) = rec.sparse_vec("xa")?;
        assert_eq!(entries.len(), 2);
        let mut outs = BTreeMap::new();
        outs.insert("out_kap".into(), Value::Real(4.2));
        outs.insert(
            "out_jac".into(),
            Value::SparseVec {
                len: 3,
                entries: vec![(2, 1.5)],
            },
        );
        outs.insert("out_ierr".into(), Value::Int(0));
        Ok(outs)
    });

    let chk = reg.check(Cursor::new(&buf)).unwrap();
    assert!(chk.is_ok(), "{:?}", chk.issues);
    assert!(chk.families["KAP"].has_handler);
    assert_eq!(chk.families["KAP"].config_count, 1);
    assert_eq!(chk.families["KAP"].records, 2);

    let summary = reg.replay(Cursor::new(&buf)).unwrap();
    assert!(!summary.all_identical());
    let kap = &summary.families["KAP"];
    assert_eq!((kap.calls, kap.identical), (2, 1));
    let (ctx, diff) = kap.first.as_ref().unwrap();
    assert!(ctx.contains("k=6"), "{ctx}");
    assert_eq!(diff.mismatches.len(), 1);
    assert_eq!(diff.mismatches[0].field, "jac(species_b)");
}

#[test]
fn declared_kernel_without_rust_handler_tracks_unimplemented_family() {
    let manifest = ProbeManifest::from_toml_str(
        r#"
version = 1

[[probes]]
family = "NET"
kind = "kernel"
schema = "site:i id:i model:i solver_iter:i k:i temp:r out_eps:r out_ierr:i"
"#,
    )
    .unwrap();
    let capture_text = format!(
        "RUN\n\
         SCHEMA NET site:i id:i model:i solver_iter:i k:i temp:r out_eps:r \
         out_ierr:i\n\
         NET 11 1 2 0 1 {r} {r} 0\n",
        r = spyres_replay::record::encode_real(1.0)
    );

    let mut reg = ReplayRegistry::builtin();
    reg.register_manifest(manifest.clone());
    let chk = reg.check(Cursor::new(&capture_text)).unwrap();
    assert!(chk.is_ok(), "{:?}", chk.issues);
    assert!(!chk.families["NET"].has_handler);

    let summary = spyres_replay::replay_with_manifest(
        Cursor::new(&capture_text),
        manifest,
    )
    .unwrap();
    assert_eq!(summary.unimplemented_families.get("NET"), Some(&1));
    assert!(!summary.all_identical());
}

fn sample_kap_config_tokens() -> Vec<String> {
    let mut toks = vec![
        "Zbase=3F947AE147AE147B".to_string(),
        "kap_option='gs98'".to_string(),
        "kap_CO_option='gs98_co'".to_string(),
        "kap_lowT_option='lowT_fa05_gs98'".to_string(),
        "aesopus_filename=''".to_string(),
        "kap_blend_logT_upper_bdy=400F0A3D70A3D70A".to_string(),
        "kap_blend_logT_lower_bdy=400E666666666666".to_string(),
        "cubic_interpolation_in_X=F".to_string(),
        "cubic_interpolation_in_Z=F".to_string(),
        "include_electron_conduction=T".to_string(),
        "use_blouin_conductive_opacities=T".to_string(),
        "use_Zbase_for_Type1=T".to_string(),
        "use_Type2_opacities=T".to_string(),
        "kap_Type2_full_off_X=3F50624DD2F1A9FC".to_string(),
        "kap_Type2_full_on_X=3EB0C6F7A0B5ED8D".to_string(),
        "kap_Type2_full_off_dZ=3F50624DD2F1A9FC".to_string(),
        "kap_Type2_full_on_dZ=3F847AE147AE147B".to_string(),
        "logT_Compton_blend_hi=40216147AE147AE1".to_string(),
        "logR_Compton_blend_lo=C01FF5C28F5C28F6".to_string(),
        "show_info=F".to_string(),
        "dbg=F".to_string(),
        "use_other_elect_cond_opacity=F".to_string(),
        "use_other_compton_opacity=F".to_string(),
        "use_other_radiative_opacity=F".to_string(),
    ];
    for i in 1..=10 {
        toks.push(format!("kap_ctrl({i})=0000000000000000"));
        toks.push(format!("kap_integer_ctrl({i})=0"));
        toks.push(format!("kap_logical_ctrl({i})=F"));
        toks.push(format!("kap_character_ctrl({i})=''"));
    }
    toks
}

#[test]
fn config_kap_and_kap_ec_validate_controls_and_reject_hooks() {
    let toks = sample_kap_config_tokens();
    let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    let cfg = spyres_replay::kap::kap_config_from_config(&refs).unwrap();
    assert_eq!(cfg.zbase, 0.02);
    assert!(cfg.include_electron_conduction);

    let bad_hook: Vec<&str> = toks
        .iter()
        .map(|s| {
            if s.starts_with("use_other_radiative_opacity=") {
                "use_other_radiative_opacity=T"
            } else {
                s.as_str()
            }
        })
        .collect();
    let err =
        spyres_replay::kap::kap_config_from_config(&bad_hook).unwrap_err();
    assert!(err.0.contains("use_other_radiative_opacity"), "{err}");

    let ec_cfg_map = spyres_replay::kap::kap_ec_config_spec()
        .parse_tokens(
            "KAP_EC",
            ["use_blouin_conductive_opacities=F"].into_iter(),
        )
        .unwrap();
    let ec_cfg =
        spyres_replay::kap::kap_ec_config_from_map(&ec_cfg_map).unwrap();
    assert!(!ec_cfg.use_blouin_conductive_opacities);

    assert!(spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::OutOfBounds("oob")
    ));
    assert!(spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::InvalidComposition("bad comp")
    ));
    assert!(spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::NumericalFailure("nan")
    ));
    assert!(!spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::MissingTable("missing")
    ));
    assert!(!spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::InvalidOption("opt".into())
    ));
    assert!(!spyres_replay::kap::is_eval_kap_error(
        &spyres_kap::KapError::TableIo("io".into())
    ));
}

#[test]
fn non_eval_kap_error_records_ierr_mismatch() {
    let toks = sample_kap_config_tokens();
    // When MESA returns `ierr != 0`, non-evaluation errors (e.g. missing
    // AESOPUS file -> `TableIo`) must record an `ierr` mismatch instead of
    // passing silently.
    let bad_aesopus_cfg: String = toks
        .iter()
        .map(|s| {
            if s.starts_with("kap_lowT_option=") {
                "kap_lowT_option='AESOPUS'"
            } else if s.starts_with("aesopus_filename=") {
                "aesopus_filename='nonexistent_aesopus_table_1506.h5'"
            } else {
                s.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let rec_line = format!(
        "KAP 7 1 1 0 1 2,6 {:016X},{:016X} {:016X} {:016X} \
         {:016X} {:016X} {:016X} {:016X} {:016X} {:016X} \
         {:016X},{:016X},{:016X},{:016X} {:016X} {:016X} {:016X} \
         {:016X},{:016X} -1",
        0.7_f64.to_bits(),
        0.02_f64.to_bits(),
        (-8.0_f64).to_bits(),
        3.5_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        1.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        1.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
        0.0_f64.to_bits(),
    );
    let mut replay_text = String::from("RUN\n");
    replay_text.push_str("SCHEMA KAP ");
    replay_text.push_str(spyres_replay::kap::KAP_SCHEMA);
    replay_text.push('\n');
    replay_text.push_str("CONFIG KAP ");
    replay_text.push_str(&bad_aesopus_cfg);
    replay_text.push('\n');
    replay_text.push_str(&rec_line);
    replay_text.push('\n');
    let bad_summary =
        spyres_replay::replay(std::io::Cursor::new(replay_text)).unwrap();
    assert!(!bad_summary.all_identical());
    let kap_res = &bad_summary.families["KAP"];
    assert_eq!(kap_res.calls, 1);
    assert_eq!(kap_res.identical, 0);
    let (_, diff) = kap_res.first.as_ref().unwrap();
    assert_eq!(diff.discrete.len(), 1);
    assert!(
        diff.discrete[0].contains("ierr:")
            && diff.discrete[0].contains("unexpected error class"),
        "{:?}",
        diff.discrete
    );
}
