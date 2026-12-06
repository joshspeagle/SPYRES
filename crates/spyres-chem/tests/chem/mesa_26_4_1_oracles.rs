// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact 0-ULP IEEE-754 parity suite for `spyres-chem` against MESA `26.4.1`
//! (`libchem.a` + `CRMATH`, `benchmarks/fortran_mesa/chem_oracles/`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::HashMap;

use spyres_chem::{
    ag89_yesol, ag89_zsol, category_id, chem_get_element_id, chem_get_solar,
    chem_m_div_h, chem_m_div_h_by_id, chem_xsol, element_atomic_weights,
    generate_long_nuclide_names, generate_nuclide_names,
    generate_nuclide_names_fortran, generate_nuclide_names_fortran_signed,
    generate_nuclide_set, get_composition_info,
    get_composition_info_from_props, get_nuclide_index_in_set,
    get_partition_fcn_indx, get_stable_mass_frac,
    lodders03_element_atom_percent, rates_category_id, solar_cno_fraction,
    solar_element_zfrac, try_element_atomic_weights, try_solar_cno_fraction,
    try_solar_element_zfrac, ChemError, Lodders03Table, NuclideCatalog,
    SolarScale, SpeciesProps, AG89_TABLE, MAX_EL_Z, NPART, NUM_CHEM_ELEMENTS,
    SOLSIZ, T_PART,
};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_utils::require_zero_skips_enabled;

const CHEM_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/chem_oracles/mesa_26_4_1_chem_oracles.tsv"
);

#[derive(Debug, Clone)]
struct OracleRow<'a> {
    category: &'a str,
    case_id: &'a str,
    arg1: &'a str,
    arg2: &'a str,
    int_val: i64,
    str_val: &'a str,
    hex_bits: Option<u64>,
}

fn parse_hex_bits(raw: &str) -> u64 {
    let stripped = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| {
            panic!("expected 0x-prefixed hex bits, got {raw:?}")
        });
    u64::from_str_radix(stripped, 16)
        .unwrap_or_else(|e| panic!("invalid hex {raw:?}: {e}"))
}

fn assert_hex_bits(label: &str, actual: f64, expected_bits: u64) {
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: bit mismatch got {:#018x} ({actual:.17e}), expected {expected_bits:#018x} ({:.17e})",
        actual.to_bits(),
        f64::from_bits(expected_bits)
    );
}

fn parse_oracle_rows() -> Vec<OracleRow<'static>> {
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (idx, line) in CHEM_ORACLES_TSV.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("category\t") {
            saw_header = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            cols.len(),
            8,
            "line {} expected 8 columns, got {cols:?}",
            idx + 1
        );
        let int_val: i64 = cols[4].trim().parse().unwrap_or_else(|e| {
            panic!("line {} bad int_val {:?}: {e}", idx + 1, cols[4])
        });
        let hex_bits = (cols[6].trim() != "-").then(|| parse_hex_bits(cols[6]));
        rows.push(OracleRow {
            category: cols[0],
            case_id: cols[1],
            arg1: cols[2],
            arg2: cols[3],
            int_val,
            str_val: cols[5],
            hex_bits,
        });
    }
    assert!(
        saw_header,
        "missing TSV header in mesa_26_4_1_chem_oracles.tsv"
    );
    assert!(!rows.is_empty(), "empty chem oracle table");
    rows
}

fn row_usize(row: &OracleRow<'_>) -> usize {
    usize::try_from(row.int_val).unwrap_or_else(|e| {
        panic!(
            "expected non-negative usize oracle int_val {}: {e}",
            row.int_val
        )
    })
}

fn scale_from_oracle_name(name: &str) -> SolarScale {
    match name {
        "AG89" => SolarScale::Ag89,
        "GN93" => SolarScale::Gn93,
        "GS98" => SolarScale::Gs98,
        "L03" => SolarScale::L03,
        "AGS05" => SolarScale::Ags05,
        "AGSS09" => SolarScale::Agss09,
        "L09" => SolarScale::L09,
        "A09_Prz" => SolarScale::A09Prz,
        "MB22_photospheric" => SolarScale::Mb22Photospheric,
        "AAG21_photospheric" => SolarScale::Aag21Photospheric,
        other => panic!("unexpected oracle scale {other:?}"),
    }
}

#[test]
fn mesa_26_4_1_chem_catalog_lookups_sets_and_custom_io_0_ulp() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_oracle_rows();
        let cat = NuclideCatalog::builtin();
        let cat_ref = NuclideCatalog::builtin_ref();
        assert_eq!(cat.len(), cat_ref.len());

        // Verify uninit, catalog_meta, nuclide, and el_bounds rows bitwise.
        assert!(NuclideCatalog::from_isotopes_str("").is_err());
        assert!(Lodders03Table::from_lodders03_str("").is_err());
        for row in &rows {
            match row.category {
                "uninit" => match row.case_id {
                    "get_nuclide_index_h1"
                    | "chem_get_element_id_he"
                    | "chem_get_solar_h1" => {
                        assert_eq!(row.int_val, -1);
                    }
                    "chem_Xsol_h1" | "lodders03_fe56" => {
                        assert_hex_bits(
                            row.case_id,
                            -1.0_f64,
                            row.hex_bits.unwrap(),
                        );
                    }
                    "get_lodders03_fe56" => {
                        assert_eq!(row.int_val, -9);
                        assert_hex_bits(
                            row.case_id,
                            0.0_f64,
                            row.hex_bits.unwrap(),
                        );
                    }
                    other => panic!("unexpected uninit {other:?}"),
                },
                "catalog_meta" => match row.case_id {
                    "num_chem_isos" => {
                        assert_eq!(cat.len(), row_usize(row));
                    }
                    "del_Mp" => assert_hex_bits(
                        "del_Mp",
                        cat.del_mp(),
                        row.hex_bits.unwrap(),
                    ),
                    "del_Mn" => assert_hex_bits(
                        "del_Mn",
                        cat.del_mn(),
                        row.hex_bits.unwrap(),
                    ),
                    other => panic!("unexpected catalog_meta {other:?}"),
                },
                "nuclide" => {
                    let iso = cat
                        .get_by_name(row.case_id)
                        .unwrap_or_else(|| panic!("missing {:?}", row.case_id));
                    match row.arg1 {
                        "chem_id" => {
                            assert_eq!(iso.chem_id, row_usize(row));
                            assert_eq!(iso.name, row.str_val);
                        }
                        "Z" => assert_eq!(iso.z, row_usize(row)),
                        "N" => assert_eq!(iso.n, row_usize(row)),
                        "isomeric_state" => {
                            assert_eq!(
                                usize::from(iso.isomeric_state),
                                row_usize(row)
                            );
                        }
                        "W" => assert_hex_bits(
                            row.case_id,
                            iso.w,
                            row.hex_bits.unwrap(),
                        ),
                        "mass_excess" => assert_hex_bits(
                            row.case_id,
                            iso.mass_excess,
                            row.hex_bits.unwrap(),
                        ),
                        "binding_energy" => assert_hex_bits(
                            row.case_id,
                            iso.binding_energy,
                            row.hex_bits.unwrap(),
                        ),
                        "Z53" => assert_hex_bits(
                            row.case_id,
                            iso.z53,
                            row.hex_bits.unwrap(),
                        ),
                        "pfcn_1" => {
                            assert_hex_bits(
                                row.case_id,
                                iso.pfcn[0],
                                row.hex_bits.unwrap(),
                            );
                        }
                        "pfcn_24" => assert_hex_bits(
                            row.case_id,
                            iso.pfcn[NPART - 1],
                            row.hex_bits.unwrap(),
                        ),
                        other => panic!("unexpected nuclide field {other:?}"),
                    }
                }
                "el_bounds" => {
                    let z: usize = row.arg1.parse().unwrap();
                    assert!(z <= MAX_EL_Z);
                    match row.case_id {
                        "min_max_N" => {
                            assert_eq!(
                                cat.element_min_n(z),
                                Some(row_usize(row))
                            );
                        }
                        "max_N" => {
                            assert_eq!(
                                cat.element_max_n(z),
                                Some(row_usize(row))
                            );
                        }
                        other => panic!("unexpected el_bounds {other:?}"),
                    }
                }
                "lookup_iso" => {
                    let expected = if row.int_val < 0 {
                        None
                    } else {
                        Some(row_usize(row))
                    };
                    let got = cat.get_nuclide_index(row.arg1);
                    assert_eq!(
                        got, expected,
                        "{}({:?})",
                        row.case_id, row.arg1
                    );
                    assert_eq!(
                        cat_ref.get_by_name(row.arg1).map(|e| e.chem_id),
                        expected
                    );
                }
                "lookup_el" => {
                    let expected = if row.int_val < 0 {
                        None
                    } else {
                        Some(row_usize(row))
                    };
                    assert_eq!(
                        chem_get_element_id(row.arg1),
                        expected,
                        "chem_get_element_id({:?})",
                        row.arg1
                    );
                }
                "lookup_cat" => {
                    let got = match row.case_id {
                        "category_id" => category_id(row.arg1),
                        "rates_category_id" => rates_category_id(row.arg1),
                        other => panic!("unexpected lookup_cat {other:?}"),
                    };
                    assert_eq!(
                        got,
                        row_usize(row),
                        "{}({:?})",
                        row.case_id,
                        row.arg1
                    );
                }
                "lookup_cat_all" => {
                    assert_eq!(category_id(row.case_id), row_usize(row));
                    assert_eq!(rates_category_id(row.case_id), row_usize(row));
                }
                "lookup_zn" => {
                    let expected = if row.int_val <= 0 {
                        None
                    } else {
                        Some(row_usize(row))
                    };
                    if row.case_id.starts_with("zn_") {
                        let z: usize = row.arg1.parse().unwrap();
                        let n: usize = row.arg2.parse().unwrap();
                        assert_eq!(
                            cat.lookup_zn(z, n),
                            expected,
                            "{}",
                            row.case_id
                        );
                    } else {
                        let mut parts = row.arg1.split(',');
                        let z: usize = parts.next().unwrap().parse().unwrap();
                        let n: usize = parts.next().unwrap().parse().unwrap();
                        let isom: u8 = row.arg2.parse().unwrap();
                        assert_eq!(
                            cat.lookup_zn_isomeric_state(z, n, isom),
                            expected,
                            "{}",
                            row.case_id
                        );
                    }
                }
                "pfcn_indx" => {
                    let t9 = f64::from_bits(row.hex_bits.unwrap());
                    assert_eq!(
                        get_partition_fcn_indx(t9),
                        row_usize(row),
                        "pfcn_indx case {}",
                        row.case_id
                    );
                }
                "names_short" | "names_long" | "nuclide_set" | "custom_io"
                | "ag89" | "lodders03_all" | "lodders03_edge"
                | "atomic_weight" | "solar_zfrac" | "m_div_h"
                | "m_div_h_edge" | "energetics" | "stable_decay"
                | "composition" => {}
                other => panic!("unhandled oracle category {other:?}"),
            }
        }
        let _ = T_PART[0];

        // Verify short & long generated nuclide names (no catch-all `_ => {}`).
        let short_single =
            generate_nuclide_names_fortran(&[0, 13, 120], &[1, 26, 300])
                .unwrap();
        let short_dual =
            generate_nuclide_names_fortran(&[13, 13], &[26, 26]).unwrap();
        let short_neg =
            generate_nuclide_names_fortran_signed(&[1, 26, -1], &[1, 56, 1])
                .unwrap();
        let long_dual =
            generate_long_nuclide_names(&[0, 13, 13, 120], &[1, 26, 26, 300]);
        let trimmed_short =
            generate_nuclide_names(&[0, 13, 120], &[1, 26, 300]);
        assert_eq!(trimmed_short, vec!["neut", "al26", "*****"]);
        for row in &rows {
            if row.category == "names_short" {
                let idx = row_usize(row) - 1;
                match row.case_id {
                    "single" => assert_eq!(short_single[idx], row.str_val),
                    "dual_al26" => assert_eq!(short_dual[idx], row.str_val),
                    "std_neg" => assert_eq!(short_neg[idx], row.str_val),
                    other => panic!("unexpected names_short {other:?}"),
                }
            } else if row.category == "names_long" {
                let idx = row_usize(row) - 1;
                match row.case_id {
                    "dual_al26" => assert_eq!(long_dual[idx], row.str_val),
                    other => panic!("unexpected names_long {other:?}"),
                }
            }
        }

        // Verify nuclide_set sorting & rank lookup (including >8-char truncation & duplicates).
        let set_input = [
            "o16",
            "h1",
            "he4",
            "c12",
            "fe56",
            "al26-1",
            "al26",
            "neut",
            "123456789",
            "  sp2   ",
        ];
        assert!(matches!(
            get_nuclide_index_in_set("c12", &[]),
            Err(ChemError::InvalidInput { .. })
        ));
        let nset = generate_nuclide_set(&set_input);
        for row in &rows {
            if row.category != "nuclide_set" {
                continue;
            }
            match row.case_id {
                "sorted" => {
                    let pos: usize = row.arg1.parse::<usize>().unwrap() - 1;
                    assert_eq!(nset[pos].rank, row_usize(row));
                    assert_eq!(nset[pos].nuclide, row.str_val);
                }
                "rank_in_set" => {
                    let expected = if row.int_val < 0 {
                        None
                    } else {
                        Some(row_usize(row))
                    };
                    assert_eq!(
                        get_nuclide_index_in_set(row.arg1, &nset).unwrap(),
                        expected,
                        "rank_in_set({:?})",
                        row.arg1
                    );
                }
                "dup_c12" => {
                    let dup_set =
                        generate_nuclide_set(&["c12", "h1", "c12", "he4"]);
                    assert_eq!(
                        get_nuclide_index_in_set("c12", &dup_set).unwrap(),
                        Some(row_usize(row))
                    );
                }
                other => panic!("unexpected nuclide_set {other:?}"),
            }
        }

        // Verify custom isotopes.data parsing edge cases against libchem.a results.
        let custom_a = "\
header skipped (any col count)
d2  2.0141018  1  1  1.0  13.0  EXTRA_IGNORED
 1.0  2.0  3.0  4.0  5.0  6.0  7.0  8.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
h1  NaN  1  0  Inf  7.5
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
neut  1.0086649  0  1  0.5  8.5
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0\n\n   \n\
";
        let cat_a =
            NuclideCatalog::from_isotopes_str(custom_a).expect("custom_a");
        let custom_mid_blank = "\
header
h1  1.007825  1  0  0.5  7.28897
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0

neut  1.008665  0  1  0.5  8.0713
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
";
        assert!(NuclideCatalog::from_isotopes_str(custom_mid_blank).is_err());

        let custom_noncontig = "\
header
al26-1  26.0  13  13  5.0  -12.2
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
h1  1.007825  1  0  0.5  7.28897
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
al26-2  26.0  13  13  0.0  -12.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0
";
        let cat_nc = NuclideCatalog::from_isotopes_str(custom_noncontig)
            .expect("noncontig");
        for row in &rows {
            if row.category != "custom_io" {
                continue;
            }
            match row.case_id {
                "custom_a_ierr" | "noncontig_ierr" => {
                    assert_eq!(row.int_val, 0);
                }
                "custom_mid_blank_ierr" => {
                    assert_ne!(row.int_val, 0);
                    assert!(NuclideCatalog::from_isotopes_str(
                        custom_mid_blank
                    )
                    .is_err());
                }
                "custom_a_n" => assert_eq!(cat_a.len(), row_usize(row)),
                "custom_a_del_Mp" => assert_hex_bits(
                    "custom_a_del_Mp",
                    cat_a.del_mp(),
                    row.hex_bits.unwrap(),
                ),
                "custom_a_del_Mn" => assert_hex_bits(
                    "custom_a_del_Mn",
                    cat_a.del_mn(),
                    row.hex_bits.unwrap(),
                ),
                "custom_a_d2_be" => assert_hex_bits(
                    "custom_a_d2_be",
                    cat_a.get_by_name("d2").unwrap().binding_energy,
                    row.hex_bits.unwrap(),
                ),
                "custom_a_h1_spin" => assert_hex_bits(
                    "custom_a_h1_spin",
                    cat_a.get_by_name("h1").unwrap().spin,
                    row.hex_bits.unwrap(),
                ),
                "custom_a_d2_pf2" => assert_hex_bits(
                    "custom_a_d2_pf2",
                    cat_a.get_by_name("d2").unwrap().pfcn[1],
                    row.hex_bits.unwrap(),
                ),
                "noncontig_iso1" => assert_eq!(
                    cat_nc.lookup_zn_isomeric_state(13, 13, 1),
                    Some(row_usize(row))
                ),
                "noncontig_iso2" => {
                    assert_eq!(row.int_val, 0);
                    assert_eq!(
                        cat_nc.lookup_zn_isomeric_state(13, 13, 2),
                        None
                    );
                }
                other => panic!("unexpected custom_io {other:?}"),
            }
        }
    });
}

#[test]
fn mesa_26_4_1_chem_solar_decay_energetics_and_composition_0_ulp() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_oracle_rows();
        let cat = NuclideCatalog::builtin_ref();

        // Precompute weights & all 10 solar scale vectors once.
        let weights = element_atomic_weights(cat);
        let try_weights = try_element_atomic_weights(cat).expect("try_weights");
        let mut scale_vecs: HashMap<&str, [f64; NUM_CHEM_ELEMENTS]> =
            HashMap::new();
        for name in [
            "AG89",
            "GN93",
            "GS98",
            "L03",
            "AGS05",
            "AGSS09",
            "L09",
            "A09_Prz",
            "MB22_photospheric",
            "AAG21_photospheric",
        ] {
            let sc = scale_from_oracle_name(name);
            let zf = solar_element_zfrac(sc, cat);
            let tz = try_solar_element_zfrac(sc, cat)
                .expect("try_solar_element_zfrac");
            assert_eq!(zf.map(f64::to_bits), tz.map(f64::to_bits));
            assert_eq!(
                solar_cno_fraction(sc, cat).to_bits(),
                try_solar_cno_fraction(sc, cat).unwrap().to_bits()
            );
            scale_vecs.insert(name, zf);
        }

        // Verify Lodders03 runtime parser against AG89_TABLE & oracle rows.
        let mini_lodders = "\
! Table 6 header line 1
! line 2
! line 3
! line 4
! line 5
  1 H      1     99.99806     2.431e10
  2 He     4     99.983403    2.343e9
 26 Fe    56     91.754       7.780e5
";
        let lodders_tab = Lodders03Table::from_lodders03_str(mini_lodders)
            .expect("lodders parse");
        assert_eq!(
            lodders_tab
                .get_lodders03_isotopic_abundance("fe56")
                .to_bits(),
            lodders03_element_atom_percent("fe56").to_bits()
        );
        assert_eq!(
            lodders_tab
                .get_lodders03_isotopic_abundance(" fe56")
                .to_bits(),
            0.0_f64.to_bits()
        );
        let full_l03: Option<Lodders03Table> =
            spyres_utils::require_mesa_test_input_path(
                "data/chem_data/lodders03.data",
            )
            .map(|lodders_path| {
                let txt = std::fs::read_to_string(&lodders_path)
                    .expect("read lodders03.data");
                let tab = Lodders03Table::from_lodders03_str(&txt)
                    .expect("full lodders03.data");
                assert_eq!(tab.entries().len(), AG89_TABLE.len());
                for row in &AG89_TABLE {
                    assert_eq!(
                        tab.get_lodders03_isotopic_abundance(row.0).to_bits(),
                        row.5.to_bits(),
                        "lodders03.data bit mismatch on {}",
                        row.0
                    );
                }
                tab
            });
        if let Some(iso_path) = spyres_utils::require_mesa_test_input_path(
            "data/chem_data/isotopes.data",
        ) {
            let parsed = NuclideCatalog::from_isotopes_file(&iso_path)
                .expect("isotopes.data");
            assert_eq!(parsed.len(), cat.len());
            assert_eq!(parsed.del_mp().to_bits(), cat.del_mp().to_bits());
            assert_eq!(parsed.del_mn().to_bits(), cat.del_mn().to_bits());
            for (b, p) in cat.entries().iter().zip(parsed.entries().iter()) {
                assert_eq!(b.chem_id, p.chem_id);
                assert_eq!(b.name, p.name);
                assert_eq!(b.z, p.z);
                assert_eq!(b.n, p.n);
                assert_eq!(b.isomeric_state, p.isomeric_state);
                assert_eq!(b.spin.to_bits(), p.spin.to_bits());
                assert_eq!(b.mass_excess.to_bits(), p.mass_excess.to_bits());
                assert_eq!(
                    b.binding_energy.to_bits(),
                    p.binding_energy.to_bits()
                );
                assert_eq!(b.w.to_bits(), p.w.to_bits());
                assert_eq!(b.z53.to_bits(), p.z53.to_bits());
                for k in 0..NPART {
                    assert_eq!(b.pfcn[k].to_bits(), p.pfcn[k].to_bits());
                }
            }
        }

        // Verify AG89, Lodders03, atomic weights, solar scales, [M/H], and energetics rows.
        let id_h1 = cat.get_nuclide_index("h1").unwrap();
        let id_he3 = cat.get_nuclide_index("he3").unwrap();
        let id_he4 = cat.get_nuclide_index("he4").unwrap();
        let id_c12 = cat.get_nuclide_index("c12").unwrap();
        let id_n14 = cat.get_nuclide_index("n14").unwrap();
        let id_o16 = cat.get_nuclide_index("o16").unwrap();

        let mut y_ok = vec![0.0_f64; cat.len()];
        y_ok[id_c12 - 1] = 0.25;
        y_ok[id_o16 - 1] = 0.75;
        let mut y_neg = y_ok.clone();
        y_neg[id_n14 - 1] = -0.1;
        let mut y_nan = y_ok.clone();
        y_nan[id_n14 - 1] = f64::NAN;

        for row in &rows {
            match row.category {
                "ag89" => match row.case_id {
                    "zsol" => assert_hex_bits(
                        "zsol",
                        ag89_zsol(),
                        row.hex_bits.unwrap(),
                    ),
                    "yesol" => assert_hex_bits(
                        "yesol",
                        ag89_yesol(),
                        row.hex_bits.unwrap(),
                    ),
                    "chem_Xsol" => assert_hex_bits(
                        row.arg1,
                        chem_xsol(row.arg1),
                        row.hex_bits.unwrap(),
                    ),
                    "chem_get_solar_z" | "chem_get_solar_a"
                    | "chem_get_solar_x" => {
                        let expected_bits = row.hex_bits.unwrap();
                        if row.int_val != 0 {
                            assert!(chem_get_solar(row.arg1).is_none());
                            assert_eq!(expected_bits, 0);
                        } else {
                            let (z_v, a_v, x_v) = chem_get_solar(row.arg1)
                                .unwrap_or_else(|| {
                                    panic!("expected solar {:?}", row.arg1)
                                });
                            let actual = match row.case_id {
                                "chem_get_solar_z" => z_v,
                                "chem_get_solar_a" => a_v,
                                "chem_get_solar_x" => x_v,
                                _ => unreachable!(),
                            };
                            assert_hex_bits(row.arg1, actual, expected_bits);
                        }
                    }
                    other => panic!("unexpected ag89 {other:?}"),
                },
                "lodders03_all" => {
                    let actual = lodders03_element_atom_percent(row.case_id);
                    assert_hex_bits(row.case_id, actual, row.hex_bits.unwrap());
                }
                "lodders03_edge" => {
                    let expected = row.hex_bits.unwrap();
                    match row.arg1 {
                        "fn" => {
                            let actual =
                                lodders03_element_atom_percent(row.case_id);
                            assert_hex_bits(row.case_id, actual, expected);
                        }
                        "raw" => {
                            let built =
                                lodders03_element_atom_percent(row.case_id);
                            assert_hex_bits(row.case_id, built, expected);
                            if let Some(ref tab) = full_l03 {
                                let raw = tab.get_lodders03_isotopic_abundance(
                                    row.case_id,
                                );
                                assert_hex_bits(row.case_id, raw, expected);
                            }
                        }
                        other => panic!("unexpected lodders03_edge {other:?}"),
                    }
                }
                "atomic_weight" => {
                    let z = row_usize(row);
                    assert_hex_bits(
                        row.str_val,
                        weights[z - 1],
                        row.hex_bits.unwrap(),
                    );
                    assert_eq!(
                        weights[z - 1].to_bits(),
                        try_weights[z - 1].to_bits()
                    );
                }
                "solar_zfrac" => {
                    let z = row_usize(row);
                    let vec = scale_vecs[row.case_id];
                    assert_hex_bits(
                        row.case_id,
                        vec[z - 1],
                        row.hex_bits.unwrap(),
                    );
                }
                "m_div_h" | "m_div_h_edge" => {
                    let x = f64::from_bits(parse_hex_bits(row.arg1));
                    let z = f64::from_bits(parse_hex_bits(row.arg2));
                    let scale_id = row_usize(row);
                    let sc = SolarScale::from_id(scale_id).unwrap();
                    let actual_id = chem_m_div_h_by_id(x, z, scale_id).unwrap();
                    let actual_sc = chem_m_div_h(x, z, sc).unwrap();
                    assert_eq!(actual_id.to_bits(), actual_sc.to_bits());
                    assert_hex_bits(
                        row.case_id,
                        actual_id,
                        row.hex_bits.unwrap(),
                    );
                }
                "energetics" => {
                    let actual = match row.case_id {
                        "mass_excess_o16" => {
                            cat.get_mass_excess(id_o16).unwrap()
                        }
                        "get_Q_o16" => cat.get_q(id_o16).unwrap(),
                        "get_Q_c12" => cat.get_q(id_c12).unwrap(),
                        "qtotal_he3_he3" => cat
                            .reaction_qtotal(
                                2,
                                3,
                                &[id_he3, id_he3, id_he4, id_h1, id_h1],
                            )
                            .unwrap(),
                        "qtotal_3alpha" => cat
                            .reaction_qtotal(
                                3,
                                1,
                                &[id_he4, id_he4, id_he4, id_c12],
                            )
                            .unwrap(),
                        "qtotal_c12_ag" => cat
                            .reaction_qtotal(2, 1, &[id_c12, id_he4, id_o16])
                            .unwrap(),
                        "qtotal_empty" => {
                            cat.reaction_qtotal(0, 0, &[]).unwrap()
                        }
                        "binding_energy_c12_o16" => {
                            cat.binding_energy(&y_ok).unwrap()
                        }
                        "binding_energy_neg" => {
                            cat.binding_energy(&y_neg).unwrap()
                        }
                        "binding_energy_nan" => {
                            cat.binding_energy(&y_nan).unwrap()
                        }
                        other => panic!("unexpected energetics {other:?}"),
                    };
                    assert_hex_bits(row.case_id, actual, row.hex_bits.unwrap());
                }
                "uninit" | "catalog_meta" | "nuclide" | "el_bounds"
                | "lookup_iso" | "lookup_el" | "lookup_cat"
                | "lookup_cat_all" | "lookup_zn" | "pfcn_indx"
                | "names_short" | "names_long" | "nuclide_set"
                | "custom_io" | "stable_decay" | "composition" => {}
                other => panic!("unhandled oracle category {other:?}"),
            }
        }

        // Verify get_stable_mass_frac cases bitwise across all 286 output slots
        // (`be8_bug` preserves `chem/public/chem_lib.f90:620-622` `be8 -> h2` verbatim per `#1257`).
        let decay_cases: [(&str, &[&str], &[f64]); 20] = [
            ("ni56", &["ni56"], &[1.0]),
            ("be8_bug", &["be8"], &[1.0]),
            ("k40", &["k40"], &[1.0]),
            ("cl40", &["cl40"], &[1.0]),
            ("sc40", &["sc40"], &[1.0]),
            ("cl36", &["cl36"], &[1.0]),
            ("sc46", &["sc46"], &[1.0]),
            ("sc48", &["sc48"], &[1.0]),
            ("mn54", &["mn54"], &[1.0]),
            ("co58", &["co58"], &[1.0]),
            ("cu64", &["cu64"], &[1.0]),
            ("ga70", &["ga70"], &[1.0]),
            ("as74", &["as74"], &[1.0]),
            ("as76", &["as76"], &[1.0]),
            ("br78", &["br78"], &[1.0]),
            ("br80", &["br80"], &[1.0]),
            ("br82", &["br82"], &[1.0]),
            ("rb84", &["rb84"], &[1.0]),
            (
                "mix_multi",
                &["h1", "be8", "ni56", "c12", "mn54"],
                &[0.5, 0.1, 0.2, 0.15, 0.05],
            ),
            ("zero_sum", &["fe56"], &[0.0]),
        ];
        let mut decay_outputs: HashMap<&str, Vec<f64>> = HashMap::new();
        for (cid, names, abuns) in decay_cases {
            let mut z_v = Vec::with_capacity(names.len());
            let mut a_v = Vec::with_capacity(names.len());
            for &nm in names {
                let iso = cat.get_by_name(nm).unwrap();
                z_v.push(iso.z);
                a_v.push(iso.z_plus_n);
            }
            decay_outputs.insert(cid, get_stable_mass_frac(&z_v, &a_v, abuns));
        }
        let mut decay_expected: HashMap<&str, HashMap<usize, u64>> =
            HashMap::new();
        for row in &rows {
            if row.category == "stable_decay" {
                assert!(
                    decay_outputs.contains_key(row.case_id),
                    "unexpected stable_decay case {:?}",
                    row.case_id
                );
                let slot = row_usize(row) - 1;
                decay_expected
                    .entry(row.case_id)
                    .or_default()
                    .insert(slot, row.hex_bits.unwrap());
            }
        }
        for (cid, vec) in &decay_outputs {
            let slots = &decay_expected[cid];
            for (slot, &actual) in vec.iter().enumerate().take(SOLSIZ) {
                let expected_bits = slots
                    .get(&slot)
                    .copied()
                    .unwrap_or_else(|| 0.0_f64.to_bits());
                assert_hex_bits(
                    &format!("{cid}.{}", AG89_TABLE[slot].0),
                    actual,
                    expected_bits,
                );
            }
        }

        // Verify all get_composition_info & SpeciesProps / from_props cases at 0 ULP.
        let comp_cases: [(&str, &[&str], &[f64], bool); 13] = [
            ("c12_fe56_50_50", &["c12", "fe56"], &[0.5, 0.5], false),
            ("c12_fe56_basic", &["c12", "fe56"], &[0.5, 0.5], true),
            (
                "mix8_stellar",
                &["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "fe56"],
                &[0.68, 3.0e-5, 0.28, 0.008, 0.003, 0.02, 0.005, 0.00397],
                false,
            ),
            ("single_c10", &["c10"], &[1.0], true),
            ("single_n11", &["n11"], &[1.0], true),
            ("empty_num_isos_0", &[], &[], true),
            ("raw_xz_neg", &["h1", "he4"], &[0.7, 0.5], true),
            ("raw_xz_gt_one", &["h1", "he4"], &[-0.1, 0.0], true),
            ("raw_xz_nzero", &["h1", "he4"], &[1.0, -0.0], true),
            ("nan_in_h1", &["h1", "he4"], &[f64::NAN, 0.25], true),
            ("pinf_in_h1", &["h1", "he4"], &[f64::INFINITY, 0.25], true),
            (
                "ninf_in_h1",
                &["h1", "he4"],
                &[f64::NEG_INFINITY, 0.25],
                true,
            ),
            ("nan_in_c12", &["h1", "c12"], &[0.7, f64::NAN], true),
        ];
        let mut comp_results = HashMap::new();
        for (cid, names, xs, skip_p) in comp_cases {
            let cids: Vec<usize> = names
                .iter()
                .map(|&nm| cat.get_nuclide_index(nm).unwrap())
                .collect();
            let res =
                get_composition_info(cat, &cids, xs, skip_p).expect("comp");
            let props = SpeciesProps::from_catalog(cat, &cids).expect("props");
            let from_props =
                get_composition_info_from_props(&props, xs, skip_p);
            assert_hex_bits("props_abar", from_props.abar, res.abar.to_bits());
            assert_hex_bits("props_xz", from_props.xz, res.xz.to_bits());
            comp_results.insert(cid, res);
        }
        for row in &rows {
            if row.category != "composition" {
                continue;
            }
            let res = &comp_results[row.case_id];
            let actual = match row.arg1 {
                "xh" => res.xh,
                "xhe" => res.xhe,
                "xz" => res.xz,
                "abar" => res.abar,
                "zbar" => res.zbar,
                "z2bar" => res.z2bar,
                "z53bar" => res.z53bar,
                "ye" => res.ye,
                "mass_correction" => res.mass_correction,
                "sumx" => res.sumx,
                k if k.starts_with("dabar_dx_") => {
                    let idx: usize =
                        k["dabar_dx_".len()..].parse::<usize>().unwrap() - 1;
                    res.dabar_dx[idx]
                }
                k if k.starts_with("dzbar_dx_") => {
                    let idx: usize =
                        k["dzbar_dx_".len()..].parse::<usize>().unwrap() - 1;
                    res.dzbar_dx[idx]
                }
                k if k.starts_with("dmc_dx_") => {
                    let idx: usize =
                        k["dmc_dx_".len()..].parse::<usize>().unwrap() - 1;
                    res.dmc_dx[idx]
                }
                other => panic!("unexpected composition field {other:?}"),
            };
            assert_hex_bits(
                &format!("{}.{}", row.case_id, row.arg1),
                actual,
                row.hex_bits.unwrap(),
            );
        }
    });
}
