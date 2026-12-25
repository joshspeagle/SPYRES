// SPDX-License-Identifier: GPL-3.0-or-later
//! Round-trip encode/decode and malformed-input error-path tests for
//! `spyres_replay::record` (`#2245`).

#![forbid(unsafe_code)]

use std::io::Cursor;

use spyres_replay::record::{
    encode_ad, encode_int_vec, encode_real, encode_sparse_entries,
    encode_sparse_vec, encode_vec, CaptureReader, CaptureWriter, FieldType,
    MesaAd, RecordBuilder, Schema, Value, STAR_AD_LANES,
};

fn all_types_schema() -> Schema {
    let spec = [
        "i:i", "l:l", "s:s", "r:r", "a:a", "v:v", "iv:iv", "sv:sv", "m:r",
    ];
    Schema::parse(spec.into_iter()).expect("all_types schema parses")
}

#[test]
fn record_roundtrip_preserves_every_field_type_and_exact_bits() {
    let schema = all_types_schema();
    assert_eq!(
        schema.format_fields(),
        "i:i l:l s:s r:r a:a v:v iv:iv sv:sv m:r"
    );
    for (code, ty) in [
        ("i", FieldType::Int),
        ("l", FieldType::Logical),
        ("s", FieldType::Str),
        ("r", FieldType::Real),
        ("a", FieldType::Ad),
        ("v", FieldType::Vec),
        ("iv", FieldType::IntVec),
        ("sv", FieldType::SparseVec),
    ] {
        assert_eq!(FieldType::parse(code).expect("code"), ty);
        assert_eq!(ty.code(), code);
    }

    let mut d1 = [0.0_f64; STAR_AD_LANES];
    d1[0] = -1.25;
    d1[STAR_AD_LANES - 1] = 3.5e-12;
    let ad = MesaAd::new(2.75, d1);
    let dense = [0.0_f64, 1.5, 0.0, -0.0, 2.25];

    let int_val = Value::Int(-42);
    let bool_val = Value::Logical(true);
    let str_val = Value::Str("tok".into());
    let real_val = Value::Real(-0.0);
    let ad_val = Value::Ad(Box::new(ad));
    let real_vec = Value::Vec(vec![1.0, -2.5]);
    let int_vec = Value::IntVec(vec![-3, 0, 9]);
    let sparse_vec = Value::SparseVec {
        len: 5,
        entries: vec![(2, 1.5), (4, -0.0), (5, 2.25)],
    };
    let missing_val = Value::Missing;
    let entries = [
        ("i", &int_val),
        ("l", &bool_val),
        ("s", &str_val),
        ("r", &real_val),
        ("a", &ad_val),
        ("v", &real_vec),
        ("iv", &int_vec),
        ("sv", &sparse_vec),
        ("m", &missing_val),
    ];

    let mut builder = RecordBuilder::new("MIX", &schema);
    for (k, v) in entries {
        builder.set(k, v).expect("set field");
    }
    let line = builder.build().expect("line builds");
    assert!(line.starts_with("MIX "), "built line starts with family: {line}");

    let mut buf = Vec::new();
    let mut writer = CaptureWriter::new(&mut buf);
    writer.write_header("unit test capture").expect("header");
    writer.write_run().expect("run");
    writer.write_schema("MIX", &schema).expect("schema");
    writer.write_config("MIX", &[("k", "1")]).expect("config");
    writer.write_record("MIX", &entries).expect("record");
    // Directly verify encode helpers.
    assert_eq!(encode_real(-0.0), "8000000000000000");
    assert!(encode_ad(&ad).contains("/1:"));
    assert_eq!(encode_vec(&[1.0]), "3FF0000000000000");
    assert_eq!(encode_int_vec(&[7, -8]), "7,-8");
    assert_eq!(
        encode_sparse_vec(&dense),
        encode_sparse_entries(5, &[(2, 1.5), (4, -0.0), (5, 2.25)])
    );
    let _ = writer.into_inner().expect("flush");

    let mut reader = CaptureReader::new(Cursor::new(buf));
    let rec = reader
        .next_record()
        .expect("parse ok")
        .expect("one record");
    assert_eq!(reader.header, vec!["unit test capture"]);
    assert_eq!(reader.config("MIX"), Some((1, "k=1")));
    assert_eq!(reader.schema("MIX"), Some(&schema));
    assert_eq!(rec.int("i").expect("i"), -42);
    assert!(rec.logical("l").expect("l"));
    assert_eq!(rec.str("s").expect("s"), "tok");
    assert_eq!(rec.real("r").expect("r").to_bits(), (-0.0_f64).to_bits());
    let got_ad = rec.ad("a").expect("a");
    assert_eq!(got_ad.val.to_bits(), ad.val.to_bits());
    for idx in 0..STAR_AD_LANES {
        assert_eq!(got_ad.d1[idx].to_bits(), ad.d1[idx].to_bits());
    }
    assert_eq!(rec.vec("v").expect("v"), &[1.0, -2.5]);
    assert_eq!(rec.int_vec("iv").expect("iv"), &[-3, 0, 9]);
    let (sv_len, sv_entries) = rec.sparse_vec("sv").expect("sv");
    assert_eq!(sv_len, 5);
    assert_eq!(sv_entries.len(), 3);
    assert_eq!(sv_entries[0], (2, 1.5));
    assert_eq!(sv_entries[1].0, 4);
    assert_eq!(sv_entries[1].1.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(sv_entries[2], (5, 2.25));
    assert_eq!(rec.value("m"), Some(&Value::Missing));
    assert!(rec.real("m").is_err(), "Missing is rejected by typed getter");
    assert!(rec.int("r").is_err(), "wrong-type getter fails");
    assert!(reader.next_record().expect("eof").is_none());
}

#[test]
fn capture_reader_rejects_malformed_truncated_and_changed_schema_inputs() {
    let cases = [
        ("bare CONFIG", "CONFIG\n", "bare CONFIG"),
        ("bare SCHEMA", "SCHEMA\n", "bare SCHEMA"),
        ("unknown type", "SCHEMA F a:zz\n", "unknown field type"),
        (
            "record before schema",
            "F 1\n",
            "before its SCHEMA",
        ),
        (
            "schema changed",
            "SCHEMA F a:i\nSCHEMA F a:r\n",
            "schema changed",
        ),
        (
            "truncated field count",
            "SCHEMA F a:i b:r\nF 1\n",
            "has 1 fields, schema 2",
        ),
        (
            "bad int token",
            "SCHEMA F a:i\nF abc\n",
            "a=`abc`",
        ),
        (
            "bad logical token",
            "SCHEMA F a:l\nF Y\n",
            "is not T or F",
        ),
        (
            "bad hex real",
            "SCHEMA F a:r\nF zzzz\n",
            "",
        ),
        (
            "lane out of range",
            "SCHEMA F a:a\nF 3FF0000000000000/99:3FF0000000000000\n",
            "out of range",
        ),
        (
            "bad int vector",
            "SCHEMA F a:iv\nF 1,nope\n",
            "a=`1,nope`",
        ),
    ];
    for (label, input, needle) in cases {
        let mut reader = CaptureReader::new(Cursor::new(input.as_bytes()));
        let err = reader
            .next_record()
            .expect_err(&format!("{label} must fail"));
        if !needle.is_empty() {
            assert!(
                err.0.contains(needle),
                "{label}: `{}` lacks `{needle}`",
                err.0
            );
        }
    }
    assert!(FieldType::parse("bad").is_err());
    assert!(Value::Str("has blank".into()).encode().is_err());
}
