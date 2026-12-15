// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests extracted from `crates/spyres-colors/src/loader.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::atmosphere::{load_lookup_table_entries, load_vega, VegaSpectrum};
use super::filters_csv::load_instrument_filters;
use super::*;
use crate::sed_cube::{builtin_sed_cube, builtin_sed_cube_arc};
use crate::D_10PC_CM;

static TEST_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_colors_loader_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn builtin_sed_cube_arc_shares_singleton_allocation() {
    let static_ref = builtin_sed_cube();
    let arc_ref = builtin_sed_cube_arc();
    assert!(std::ptr::eq(static_ref, arc_ref.as_ref()));
}

/// A `mesa_dir` with no MESA tree under it, so every default path resolves
/// to a missing file and the packaged MESA copy is read.
const NO_MESA_TREE: &str = "/nonexistent-mesa-root";

fn packaged_only() -> ColorsFs<'static> {
    ColorsFs {
        mesa_dir: NO_MESA_TREE,
        case_dir: None,
    }
}

#[test]
fn packaged_johnson_keeps_raw_zero_points_at_load_matching_upstream() {
    let narrow_vega = VegaSpectrum {
        wavelengths: vec![4000.0, 5000.0],
        fluxes: vec![1.0e-8, 1.0e-8],
    };
    let filters = load_instrument_filters(
        "data/colors_data/filters/Generic/Johnson",
        &narrow_vega,
        packaged_only(),
    )
    .expect(
        "upstream colors_lib stores raw zero points without load rejection",
    );
    // B (`filters[0]`) overlaps `[4000, 5000]` AA, while I (`filters[1]`)
    // yields `int_filter == 0` -> `-1.0` sentinel (`synthetic.f90:111-121`
    // maps `zp <= 0` to `f64::MAX` at evaluation rather than rejecting at load).
    assert!(filters[0].vega_zero_point > 0.0);
    assert_eq!(filters[1].vega_zero_point.to_bits(), (-1.0_f64).to_bits());
}

#[test]
fn missing_path_outside_the_packaged_files_is_an_io_error() {
    let vega = load_vega(
        "data/colors_data/stellar_models/vega_flam.csv",
        packaged_only(),
    )
    .expect("packaged Vega SED");
    let err = load_instrument_filters(
        "data/colors_data/filters/Other/Set",
        &vega,
        packaged_only(),
    )
    .expect_err("a path that is neither on disk nor packaged must error");
    assert!(matches!(err, ColorsError::IoError { .. }));
    // The packaged copy answers only its exact path under `mesa_dir`.
    let err = load_vega(
        "data/colors_data/stellar_models/vega_flam.csv",
        ColorsFs {
            mesa_dir: "",
            case_dir: None,
        },
    )
    .expect_err("'/data/...' is not the packaged path under mesa_dir");
    assert!(matches!(err, ColorsError::IoError { .. }));
}

#[test]
fn file_on_disk_takes_precedence_over_the_packaged_copy() {
    let temp = TempDirGuard::new("disk_johnson");
    let inst_dir = temp.path().join("data/colors_data/filters/Generic/Johnson");
    fs::create_dir_all(&inst_dir).expect("create disk Johnson dir");
    fs::write(inst_dir.join("Johnson"), "B.dat\n").unwrap();
    fs::write(inst_dir.join("B.dat"), "w,t\n4000.0 0.5\n5000.0 0.5\n").unwrap();
    let mesa_dir = temp.path().to_str().expect("utf8 temp path");
    let fs_ctx = ColorsFs {
        mesa_dir,
        case_dir: None,
    };
    let vega =
        load_vega("data/colors_data/stellar_models/vega_flam.csv", fs_ctx)
            .expect("Vega missing on disk is read from the packaged copy");
    let filters = load_instrument_filters(
        "data/colors_data/filters/Generic/Johnson",
        &vega,
        fs_ctx,
    )
    .expect("disk filter set");
    assert_eq!(filters.len(), 1);
    assert_eq!(filters[0].wavelengths, [4000.0, 5000.0]);
}

#[test]
fn load_lookup_table_applies_upstream_defaults_and_errors_only_on_short_rows() {
    let temp = TempDirGuard::new("lookup_validation");
    let absent_path = temp.path().join("absent_cols.csv");
    fs::write(&absent_path, "#file_name, teff\na.txt, 5000.0\n")
        .expect("write absent-cols lookup table");
    let rows =
        load_lookup_table_entries(&absent_path).expect("parse 2-col table");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].teff, 5000.0);
    assert_eq!(rows[0].logg, -999.0);
    assert_eq!(rows[0].meta, 0.0);

    // `colors_utils.f90:297-332`: a failed read gives the default, a blank
    // cell gives the default, and `NaN` / `inf` read as values.
    let header = "file_name, teff, logg, meta\n";
    let cases: [(&str, &str, [f64; 3]); 4] = [
        ("non_numeric", "a.txt, abc, 4.0, 0.0", [0.0, 4.0, 0.0]),
        ("blank_cell", "a.txt, 5000.0, , 0.0", [5000.0, -999.0, 0.0]),
        ("nan_cell", "a.txt, NaN, 4.0, 0.0", [f64::NAN, 4.0, 0.0]),
        (
            "inf_cell",
            "a.txt, 5000.0, inf, 0.0",
            [5000.0, f64::INFINITY, 0.0],
        ),
    ];
    for (tag, row, want) in cases {
        let p = temp.path().join(format!("{tag}.csv"));
        fs::write(&p, format!("{header}{row}\n")).expect("write lookup");
        let r = &load_lookup_table_entries(&p).expect(tag)[0];
        for (got, w) in [r.teff, r.logg, r.meta].into_iter().zip(want) {
            let same = got.to_bits() == w.to_bits();
            assert!(same || (got.is_nan() && w.is_nan()), "{tag}");
        }
    }

    // A row shorter than a found column reads out of bounds upstream (#1288).
    let p = temp.path().join("truncated.csv");
    fs::write(&p, format!("{header}a.txt, 5000.0\n")).expect("write");
    assert!(matches!(
        load_lookup_table_entries(&p),
        Err(ColorsError::InvalidData { .. })
    ));
}

#[test]
fn packaged_gaia_filters_load_and_match_a_local_mesa_tree() {
    const GAIA: &str = "data/colors_data/filters/GAIA/GAIA";
    const VEGA: &str = "data/colors_data/stellar_models/vega_flam.csv";
    let vega = load_vega(VEGA, packaged_only()).expect("packaged Vega SED");
    let filters = load_instrument_filters(GAIA, &vega, packaged_only())
        .expect("packaged Gaia filters must load");
    let names: Vec<&str> = filters.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["G", "Gbp", "Grp", "Grvs"]);
    let counts: Vec<usize> =
        filters.iter().map(|f| f.wavelengths.len()).collect();
    assert_eq!(counts, [731, 426, 471, 963]);
    for f in &filters {
        assert!(f.vega_zero_point.is_finite() && f.vega_zero_point > 0.0);
        assert!(f.ab_zero_point.is_finite() && f.ab_zero_point > 0.0);
        assert!(f.st_zero_point.is_finite() && f.st_zero_point > 0.0);
    }

    let off_band_vega = VegaSpectrum {
        wavelengths: vec![20000.0, 30000.0],
        fluxes: vec![1.0e-8, 1.0e-8],
    };
    let off_band =
        load_instrument_filters(GAIA, &off_band_vega, packaged_only()).expect(
            "upstream colors_lib stores raw -1.0 sentinel for off-band Vega",
        );
    assert_eq!(off_band[3].name, "Grvs");
    assert_eq!(off_band[3].vega_zero_point.to_bits(), (-1.0_f64).to_bits());

    // With a local MESA tree the same paths read the files on disk, which
    // must give the same filters.
    if let Ok(mesa_dir) = std::env::var("MESA_DIR") {
        if Path::new(&mesa_dir).join(GAIA).join("GAIA").is_file() {
            let disk = ColorsFs {
                mesa_dir: &mesa_dir,
                case_dir: None,
            };
            let vega = load_vega(VEGA, disk).expect("load MESA Vega");
            let disk_filters = load_instrument_filters(GAIA, &vega, disk)
                .expect("load disk Gaia filters");
            assert_eq!(disk_filters, filters);
        }
    }
}

#[test]
fn non_last_filter_csv_error_sets_neg1_without_failing_while_last_fails() {
    let temp = TempDirGuard::new("csv_filter_order");
    let root = temp.path();
    let inst_dir = root.join("inst");
    let atm_dir = root.join("atm");
    let res_dir = root.join("results");
    fs::create_dir_all(&inst_dir).unwrap();
    fs::create_dir_all(&atm_dir).unwrap();
    fs::create_dir_all(&res_dir).unwrap();
    fs::write(inst_dir.join("inst"), "A.dat\nB.dat\n").unwrap();
    fs::write(
        inst_dir.join("A.dat"),
        "wav,trans\n3000.0 1.0\n5000.0 1.0\n7000.0 0.0\n",
    )
    .unwrap();
    fs::write(
        inst_dir.join("B.dat"),
        "wav,trans\n3000.0 0.0\n5000.0 1.0\n7000.0 1.0\n",
    )
    .unwrap();
    fs::write(
        root.join("vega.txt"),
        "# wav flux\n2000.0 1.0\n8000.0 1.0\n",
    )
    .unwrap();
    fs::write(
        atm_dir.join("lookup_table.csv"),
        "file_name, teff, logg, meta\ns1.txt, 4000.0, 4.0, 0.0\ns2.txt, 6000.0, 4.0, 0.0\n",
    )
    .unwrap();
    for fname in ["s1.txt", "s2.txt"] {
        fs::write(
            atm_dir.join(fname),
            "# wav flux\n2000.0 1.0e5\n5000.0 1.0e5\n8000.0 1.0e5\n",
        )
        .unwrap();
    }

    // With `sed_per_model = true`, CSV filename is `<filter>_SED_00000001.csv` inside `results/`.
    // Put a directory at `A_SED_00000001.csv` so filter 1 (`A`) fails CSV write while filter 2 (`B`) succeeds.
    fs::create_dir_all(res_dir.join("A_SED_00000001.csv")).unwrap();
    let cfg = ColorsLoadConfig {
        instrument: "./inst",
        stellar_atm: "./atm",
        vega_sed: "./vega.txt",
        mag_system: "Vega",
        distance: D_10PC_CM,
        z_over_x_ref: 0.0229,
        make_csv: true,
        sed_per_model: true,
        colors_results_directory: "./results",
        mesa_dir: "",
    };
    let ctx = ColorsContext::load(&cfg, Some(root)).unwrap();
    let ok_out = ctx
        .eval_and_maybe_write_csv(
            5000.0, 4.0, 0.0229, 0.0229, 6.957e10, 1, true,
        )
        .expect("last filter succeeded, so upstream synthetic resets ierr=0");
    assert_eq!(ok_out.filter_mags.len(), 2);
    assert_eq!(ok_out.filter_mags[0].to_bits(), (-1.0_f64).to_bits());
    assert!(ok_out.filter_mags[1].is_finite() && ok_out.filter_mags[1] > -1.0);

    // Negative/zero Vega zero-point is retained at load and yields `f64::MAX` on eval.
    fs::write(
        root.join("vega_zero.txt"),
        "# wav flux\n2000.0 0.0\n8000.0 0.0\n",
    )
    .unwrap();
    let zero_zp_cfg = ColorsLoadConfig {
        vega_sed: "./vega_zero.txt",
        make_csv: false,
        ..cfg.clone()
    };
    let zero_ctx = ColorsContext::load(&zero_zp_cfg, Some(root)).unwrap();
    assert_eq!(zero_ctx.filters[0].vega_zero_point, 0.0);
    let max_out = zero_ctx
        .eval_and_maybe_write_csv(
            5000.0, 4.0, 0.0229, 0.0229, 6.957e10, 1, false,
        )
        .unwrap();
    assert_eq!(max_out.filter_mags[0].to_bits(), f64::MAX.to_bits());

    // Now block last filter (`B_SED_00000002.csv` as directory) -> `HistoryEvalFailed` on last filter.
    fs::create_dir_all(res_dir.join("B_SED_00000002.csv")).unwrap();
    let err = ctx
        .eval_and_maybe_write_csv(
            5000.0, 4.0, 0.0229, 0.0229, 6.957e10, 2, true,
        )
        .expect_err("last filter CSV failure must surface HistoryEvalFailed");
    match err {
        ColorsError::HistoryEvalFailed { output, is_io, .. } => {
            assert!(is_io);
            assert_eq!(output.filter_mags[1].to_bits(), (-1.0_f64).to_bits());
            assert!(
                output.filter_mags[0].is_finite()
                    && output.filter_mags[0] > -1.0
            );
        }
        other => panic!("expected HistoryEvalFailed, got {other:?}"),
    }
}

#[test]
fn strict_loaders_trilinear_sub2_and_single_point_interval_return_errors() {
    use super::atmosphere::load_sed_file;
    use crate::sed_cube::SedCube;
    use crate::utils::find_interval;

    let temp = TempDirGuard::new("strict_errors");
    let sed_blank = temp.path().join("sed_blank.dat");
    fs::write(&sed_blank, "# header\n4000.0 1.0\n\n5000.0 2.0\n").unwrap();
    assert!(matches!(
        load_sed_file(&sed_blank),
        Err(ColorsError::InvalidData { .. })
    ));

    let sed_bad_comment = temp.path().join("sed_mid_comment.dat");
    fs::write(&sed_bad_comment, "# h\n4000.0 1.0\n# bad\n5000.0 2.0\n")
        .unwrap();
    assert!(matches!(
        load_sed_file(&sed_bad_comment),
        Err(ColorsError::InvalidData { .. })
    ));

    let vega_blank = temp.path().join("vega_blank.dat");
    fs::write(&vega_blank, "header line\n4000.0 1.0\n\n5000.0 2.0\n").unwrap();
    assert!(matches!(
        load_vega_file(&vega_blank),
        Err(ColorsError::InvalidData { .. })
    ));

    let cube_sub2 = SedCube::from_dense(
        vec![5000.0],
        vec![4.0, 4.5],
        vec![0.0, 0.5],
        vec![4000.0, 5000.0],
        vec![1.0; 8],
    )
    .unwrap();
    assert!(matches!(
        cube_sub2.eval_sed_trilinear(5000.0, 4.2, 0.2, 1.0, 1.0),
        Err(ColorsError::InvalidArrayLength { .. })
    ));

    assert_eq!(find_interval(&[5.0], 3.0).unwrap(), (0, 0.0));
    assert_eq!(find_interval(&[5.0], 5.0).unwrap(), (0, 0.0));
    assert_eq!(find_interval(&[5.0], 6.0).unwrap(), (-1, 1.0));
    assert!(matches!(
        find_interval(&[5.0], f64::NAN),
        Err(ColorsError::InvalidData { .. })
    ));
}

#[test]
fn clamp_m_div_h_matches_fortran_max_min_and_nan_semantics() {
    assert_eq!(
        clamp_m_div_h(-1.2, -0.5, 0.5).to_bits(),
        (-0.5_f64).to_bits()
    );
    assert_eq!(clamp_m_div_h(0.1, -0.5, 0.5).to_bits(), 0.1_f64.to_bits());
    assert_eq!(clamp_m_div_h(1.2, -0.5, 0.5).to_bits(), 0.5_f64.to_bits());
    assert_eq!(
        clamp_m_div_h(f64::NAN, -0.5, 0.5).to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(clamp_m_div_h(0.2, 0.5, -0.5).to_bits(), 0.5_f64.to_bits());
    assert!(clamp_m_div_h(0.0, -0.5, f64::NAN).is_nan());
    assert_eq!(
        clamp_m_div_h(0.0, f64::NAN, 0.5).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        clamp_m_div_h(1.0, f64::NAN, 0.5).to_bits(),
        0.5_f64.to_bits()
    );
}

#[test]
fn eval_and_maybe_write_csv_with_nan_raw_metallicity_uses_lu_meta_max() {
    let temp = TempDirGuard::new("nan_metallicity");
    let root = temp.path();
    let inst_dir = root.join("inst");
    let atm_dir = root.join("atm");
    fs::create_dir_all(&inst_dir).unwrap();
    fs::create_dir_all(&atm_dir).unwrap();
    fs::write(inst_dir.join("inst"), "V.dat\n").unwrap();
    fs::write(
        inst_dir.join("V.dat"),
        "wav,trans\n3000.0 1.0\n5000.0 1.0\n7000.0 1.0\n",
    )
    .unwrap();
    fs::write(
        root.join("vega.txt"),
        "# wav flux\n2000.0 1.0\n8000.0 1.0\n",
    )
    .unwrap();
    fs::write(
        atm_dir.join("lookup_table.csv"),
        "file_name, teff, logg, meta\n\
         lo_1.txt, 4000.0, 4.0, -0.5\n\
         lo_2.txt, 6000.0, 4.0, -0.5\n\
         hi_1.txt, 4000.0, 4.0, 0.5\n\
         hi_2.txt, 6000.0, 4.0, 0.5\n",
    )
    .unwrap();
    for fname in ["lo_1.txt", "lo_2.txt"] {
        fs::write(
            atm_dir.join(fname),
            "# wav flux\n2000.0 1.0e5\n5000.0 1.0e5\n8000.0 1.0e5\n",
        )
        .unwrap();
    }
    for fname in ["hi_1.txt", "hi_2.txt"] {
        fs::write(
            atm_dir.join(fname),
            "# wav flux\n2000.0 2.0e5\n5000.0 2.0e5\n8000.0 2.0e5\n",
        )
        .unwrap();
    }

    let cfg_nan = ColorsLoadConfig {
        instrument: "./inst",
        stellar_atm: "./atm",
        vega_sed: "./vega.txt",
        mag_system: "Vega",
        distance: D_10PC_CM,
        z_over_x_ref: f64::NAN,
        make_csv: false,
        sed_per_model: false,
        colors_results_directory: "./results",
        mesa_dir: "",
    };
    let ctx_nan = ColorsContext::load(&cfg_nan, Some(root)).unwrap();
    let out_nan = ctx_nan
        .eval_and_maybe_write_csv(
            5000.0, 4.0, 0.0229, 0.0229, 6.957e10, 1, false,
        )
        .expect(
            "NaN raw metallicity must follow Fortran max(min()) without panic",
        );

    let cfg_ref = ColorsLoadConfig {
        z_over_x_ref: 0.0229,
        ..cfg_nan
    };
    let ctx_ref = ColorsContext::load(&cfg_ref, Some(root)).unwrap();
    let out_hi = ctx_ref
        .eval_and_maybe_write_csv(
            5000.0, 4.0, 0.0229, 0.229, 6.957e10, 1, false,
        )
        .unwrap();
    let out_lo = ctx_ref
        .eval_and_maybe_write_csv(5000.0, 4.0, 0.0, 0.0, 6.957e10, 1, false)
        .unwrap();

    assert_ne!(
        out_nan.filter_mags[0].to_bits(),
        out_lo.filter_mags[0].to_bits()
    );
    assert_eq!(
        out_nan.filter_mags[0].to_bits(),
        out_hi.filter_mags[0].to_bits()
    );
}
