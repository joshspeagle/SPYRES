// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` Group 1 Solar Johnson photometry oracle test (`#454`, `#601`).
//!
//! Compares `evaluate_star_history_row` under `NumericsMode::Strict` against
//! upstream IEEE-754 hex captures from `colors/test/src/test_colors.f90:183-197`
//! (`mesa-module-hex-v1` `colors/exact_tested_values.tsv` records `6..15`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_colors::Z_OVER_X_REF_GS98;
use spyres_const::{L_SUN, R_SUN, STANDARD_CGRAV};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_star::controls::ColorsControls;
use spyres_star::io::history::{
    evaluate_star_history_row, evaluate_star_history_row_with_ctx,
    resolve_star_history_columns, HistoryColumnSpec,
};
use spyres_star::io::report::StepReportContext;
use spyres_star::{StarControls, StarError, StarJobControls, StarModel};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_colors_oracle_test_{tag}_{}_{id}",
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

fn solar_surface_model(colors: ColorsControls) -> StarModel {
    // Inputs follow `colors/test/src/test_colors.f90:59-62`:
    // line 59 (`Teff = 5778`), line 60 (`logg = 4.44`),
    // line 61 (`Fe_H = 0`), line 62 (`R = Rsun`).
    let ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        colors,
        ..StarControls::default()
    };
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1 id");
    let he4 = cat.get_nuclide_index("he4").expect("he4 id");
    let mut model =
        StarModel::new(2, vec![h1, he4], StarJobControls::default(), ctrl);
    model.model_number = 7;
    let r0 = R_SUN;
    let g0 = spyres_math::pow(10.0, 4.44);
    let m0 = g0 * r0 * r0 / STANDARD_CGRAV;
    model.mstar = m0;
    model.t = vec![5778.0, 6200.0];
    model.r = vec![r0, 0.99 * r0];
    model.m = vec![m0, 0.99 * m0];
    model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
    model.grav = vec![g0, g0];
    model.dq = vec![0.01, 0.99];
    model.opacity = vec![1.0, 1.0];
    model.rho = vec![1.0e-7, 1.0e-6];
    model.lum = vec![L_SUN, L_SUN];
    // Choose X and Z so (Z / X) == Z_OVER_X_REF_GS98 -> [M/H] == 0.0 dex.
    let x = 0.70;
    let z = x * Z_OVER_X_REF_GS98;
    let y = 1.0 - x - z;
    model.xa = vec![x, y, x, y];
    model
}

fn signed_magnitude(bits: u64) -> i128 {
    if (bits >> 63) != 0 {
        -i128::from(bits ^ (1_u64 << 63))
    } else {
        i128::from(bits)
    }
}

fn ulp_distance(actual: f64, expected_bits: u64) -> u64 {
    let expected = f64::from_bits(expected_bits);
    if actual == 0.0 && expected == 0.0 {
        return 0;
    }
    if actual.is_nan() || expected.is_nan() {
        return if actual.is_nan() && expected.is_nan() {
            0
        } else {
            u64::MAX
        };
    }
    let a = signed_magnitude(actual.to_bits());
    let b = signed_magnitude(expected_bits);
    u64::try_from((a - b).unsigned_abs()).unwrap_or(u64::MAX)
}

#[test]
fn test_builtin_solar_johnson_history_columns() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = ColorsControls {
            use_colors: true,
            ..ColorsControls::default()
        };
        let mut model = solar_surface_model(cc);
        // `0x40da_e592_5ec1_42ce` is a SPYRES-chosen literal (not an upstream
        // value), equal to the correctly rounded `f64` for `10^(4.44 as f64)`
        // (7 ULP above decimal `10^4.44`). `solar_surface_model`'s strict-mode
        // `pow(10.0, 4.44)` returns `0x40da_e592_5ec1_42c8`, whose `log10`
        // evaluates to `4.44 - 1 ULP` rather than exact `4.44_f64`
        // (`colors/test/src/test_colors.f90:60`; `test_colors.f90:59-62` sets
        // `Teff = 5778`, `logg = 4.44`, `Fe_H = 0`, `R = Rsun`), so we keep
        // this `g0` override to feed exact `4.44_f64` into the table lookup.
        let g0 = f64::from_bits(0x40da_e592_5ec1_42ce);
        assert_eq!(model.grav[0].to_bits(), 0x40da_e592_5ec1_42c8);
        assert_ne!(
            spyres_math::log10(model.grav[0]).to_bits(),
            4.44_f64.to_bits()
        );
        assert_eq!(spyres_math::log10(g0).to_bits(), 4.44_f64.to_bits());
        // Override `solar_surface_model`'s `pow(10.0, 4.44)` gravity with `g0`.
        model.grav = vec![g0, g0];
        let dir = TempDirGuard::new("builtin_solar");
        fs::write(dir.path().join("history_columns.list"), "model_number\n")
            .expect("write list");
        let specs = resolve_star_history_columns(&model, Some(dir.path()))
            .expect("resolve default Johnson");
        let row =
            evaluate_star_history_row(&model, &specs).expect("history row");
        let names: Vec<&str> = row.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "model_number",
                "Mag_bol",
                "Flux_bol",
                "Interp_rad",
                "B",
                "I",
                "J",
                "M",
                "R",
                "U",
                "V",
            ]
        );
        // Upstream MESA `26.4.1` Group 1 Solar outputs
        // (`colors/test/src/test_colors.f90:183-197`, `mesa-module-hex-v1`
        // `colors/exact_tested_values.tsv` records `6..15`).
        // In `Strict` mode all 10 columns match MESA at 0 ULP. `J` goes through
        // `colors/private/synthetic.f90:111`, the platform `log10` (#198),
        // which strict mode reproduces from glibc 2.39 (`#198`).
        let expected = [
            ("Mag_bol", 0x4030_3bd9_4058_0275_u64),
            ("Flux_bol", 0x3e95_8a80_b289_f0bc_u64),
            ("Interp_rad", 0x3f88_9b5f_2f5a_6e1e_u64),
            ("B", 0x4015_bb38_2edc_bf58_u64),
            ("I", 0x4010_18f2_ad65_6265_u64),
            ("J", 0x400d_3c59_0bb4_538a_u64),
            ("M", 0x400a_3c38_2e3e_8e42_u64),
            ("R", 0x4011_5437_5640_16fe_u64),
            ("U", 0x4016_231d_a7c6_9e08_u64),
            ("V", 0x4013_1ba0_f14c_7a97_u64),
        ];
        let mut mismatches = Vec::new();
        for (col, mesa_bits) in expected {
            let val = row
                .iter()
                .find(|(k, _)| k == col)
                .expect("missing col")
                .1
                .as_f64();
            let got_bits = val.to_bits();
            if got_bits != mesa_bits {
                mismatches.push(format!(
                    "{col}: got 0x{got_bits:016x} ({val:.17e}), \
                     expected 0x{mesa_bits:016x} ({:.17e}), ulp={}",
                    f64::from_bits(mesa_bits),
                    ulp_distance(val, mesa_bits),
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "solar johnson history hex mismatches:\n{}",
            mismatches.join("\n")
        );
    });
}

fn assert_history_row_hex_zero_ulp(
    model: &StarModel,
    expected: &[(&str, u64)],
    tag: &str,
) {
    let dir = TempDirGuard::new(tag);
    fs::write(dir.path().join("history_columns.list"), "model_number\n")
        .expect("write list");
    let specs = resolve_star_history_columns(model, Some(dir.path()))
        .expect("resolve colors columns");
    let row = evaluate_star_history_row(model, &specs).expect("history row");
    let mut mismatches = Vec::new();
    for &(col, mesa_bits) in expected {
        let val = row
            .iter()
            .find(|(k, _)| k == col)
            .expect("missing col")
            .1
            .as_f64();
        let got_bits = val.to_bits();
        if got_bits != mesa_bits {
            mismatches.push(format!(
                "{col}: got 0x{got_bits:016x} ({val:.17e}), \
                 expected 0x{mesa_bits:016x} ({:.17e}), ulp={}",
                f64::from_bits(mesa_bits),
                ulp_distance(val, mesa_bits),
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{tag} hex mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn test_photosphere_get_xyz_association_and_clamping_match_mesa_oracle() {
    // Regression guard for `#1036` (`star/custom_colors` models 649/650/665):
    // `star/private/history.f90:285` reads `s% Z(k)` / `s% X(k)`, which
    // `get_XYZ` (`star/private/star_utils.f90:2029-2043`) computes as
    // `X = min(1, max(0, X))`, `Y = min(1, max(0, Y))`,
    // `Z = min(1, max(0, 1 - (X + Y)))` rather than left-to-right `1 - X - Y`.
    with_numerics_mode(NumericsMode::Strict, || {
        let h1 = 0.690_501_f64;
        let he3 = 0.000_034_f64;
        let he4 = 0.289_301_f64;
        let y = he3 + he4;
        let z_left = (1.0 - h1 - y).max(0.0);
        let z_mesa =
            (1.0 - (h1.clamp(0.0, 1.0) + y.clamp(0.0, 1.0))).clamp(0.0, 1.0);
        assert_ne!(z_left.to_bits(), z_mesa.to_bits());
        assert_eq!(ulp_distance(z_left, z_mesa.to_bits()), 16);

        let cc = ColorsControls {
            use_colors: true,
            ..ColorsControls::default()
        };
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let id_h1 = cat.get_nuclide_index("h1").expect("h1 id");
        let id_he3 = cat.get_nuclide_index("he3").expect("he3 id");
        let id_he4 = cat.get_nuclide_index("he4").expect("he4 id");
        let mut model = StarModel::new(
            2,
            vec![id_h1, id_he3, id_he4],
            StarJobControls::default(),
            StarControls {
                initial_mass: 7.0,
                initial_z: 0.02,
                colors: cc,
                ..StarControls::default()
            },
        );
        let r0 = 40.0 * R_SUN;
        let g0 = 115.0_f64;
        let m0 = g0 * r0 * r0 / STANDARD_CGRAV;
        model.model_number = 649;
        model.mstar = m0;
        model.t = vec![7175.0, 7200.0];
        model.r = vec![r0, 0.99 * r0];
        model.m = vec![m0, 0.99 * m0];
        model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
        model.grav = vec![g0, g0];
        model.dq = vec![0.01, 0.99];
        model.opacity = vec![1.0, 1.0];
        model.rho = vec![1.0e-9, 1.0e-8];
        model.lum = vec![4.0e3 * L_SUN, 4.0e3 * L_SUN];
        model.xa = vec![h1, he3, he4, h1, he3, he4];

        // Compiled MESA `26.4.1` Fortran oracle (`gfortran -O2 -fopenmp`,
        // generated by
        // `benchmarks/fortran_mesa/colors_history_oracle/gen_colors_history_oracle.f90`
        // linking `libcolors.a`, `libutils.a`, `libmath.a`, `libcrmath.so`,
        // `libconst.a`): `use math_lib, only: log10` (`crmath`) + `get_XYZ`
        // (`star/private/star_utils.f90:2029-2043`) +
        // `data_for_colors_history_columns(7175.0d0, log10(115.0d0), 40.0d0*rsun,
        // log10((pz/px)/z_over_x_ref), ...)`.
        let expected = [
            ("Mag_bol", 0x401d_2349_01eb_ac37_u64),
            ("Flux_bol", 0x3f53_fb5d_71ad_ea02_u64),
            ("Interp_rad", 0x3fa1_9c3c_23e7_daaa_u64),
            ("B", 0xc010_8005_94f2_a50f_u64),
            ("I", 0xc012_9dbb_3ff2_7437_u64),
            ("J", 0xc013_3d4d_c016_1c10_u64),
            ("M", 0xc013_f426_4dd9_d0cc_u64),
            ("R", 0xc012_058a_394a_00e1_u64),
            ("U", 0xc00e_39a4_3e94_86ac_u64),
            ("V", 0xc011_5591_0cee_1a5c_u64),
        ];
        assert_history_row_hex_zero_ulp(&model, &expected, "get_xyz_v1");

        // Clamping check (`star_utils.f90:2037,2041-2042`): `X` > 1 clamps to 1
        // before subtracting `Y`, yielding `Z = 0` and clamping `[M/H]` to the
        // lookup minimum rather than going negative in `1 - X - Y`.
        model.xa = vec![1.0005, 0.0, 0.01, 1.0, 0.0, 0.0];
        let dir = TempDirGuard::new("get_xyz_clamp");
        fs::write(dir.path().join("history_columns.list"), "model_number\n")
            .expect("write list");
        let specs = resolve_star_history_columns(&model, Some(dir.path()))
            .expect("resolve colors columns");
        let clamped_row =
            evaluate_star_history_row(&model, &specs).expect("clamped row");
        model.xa = vec![1.0, 0.0, 0.01, 1.0, 0.0, 0.0];
        let exact_row =
            evaluate_star_history_row(&model, &specs).expect("exact row");
        for ((k_a, v_a), (k_b, v_b)) in clamped_row.iter().zip(&exact_row) {
            assert_eq!(k_a, k_b);
            assert_eq!(
                v_a.as_f64().to_bits(),
                v_b.as_f64().to_bits(),
                "clamped X>1 mismatch on {k_a}"
            );
        }
    });
}

#[test]
fn test_colors_history_crmath_log10_matches_mesa_history_o_oracle() {
    // MESA `26.4.1` `libstar.a(history.o)` invokes `__crmath_MOD_log10_r_dp_`
    // for both `m_div_h` (`star/private/history.f90:285`) and `log10(s% grav(1))`
    // (`:292`), whereas `libcolors.a` (`bolometric.o`, `synthetic.o`) invokes
    // `libm` `log10` internally. Verify `StarModel` evaluation at `grav=115.002`
    // (where `crmath` and `libm` differ by 1 ULP on `log10(grav)`) against
    // compiled MESA `26.4.1` Fortran outputs.
    with_numerics_mode(NumericsMode::Strict, || {
        let g0 = 115.002_f64;
        assert_ne!(
            spyres_math::log10(g0).to_bits(),
            spyres_math::libm_log10(g0).to_bits(),
        );
        let h1 = 0.6901_f64;
        let he4 = 0.2898_f64;

        let cc = ColorsControls {
            use_colors: true,
            ..ColorsControls::default()
        };
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let id_h1 = cat.get_nuclide_index("h1").expect("h1 id");
        let id_he4 = cat.get_nuclide_index("he4").expect("he4 id");
        let mut model = StarModel::new(
            2,
            vec![id_h1, id_he4],
            StarJobControls::default(),
            StarControls {
                initial_mass: 7.0,
                initial_z: 0.02,
                colors: cc.clone(),
                ..StarControls::default()
            },
        );
        let r0 = 40.0 * R_SUN;
        let m0 = g0 * r0 * r0 / STANDARD_CGRAV;
        model.model_number = 652;
        model.mstar = m0;
        model.t = vec![7175.0, 7200.0];
        model.r = vec![r0, 0.99 * r0];
        model.m = vec![m0, 0.99 * m0];
        model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
        model.grav = vec![g0, g0];
        model.dq = vec![0.01, 0.99];
        model.opacity = vec![1.0, 1.0];
        model.rho = vec![1.0e-9, 1.0e-8];
        model.lum = vec![4.0e3 * L_SUN, 4.0e3 * L_SUN];
        model.xa = vec![h1, he4, h1, he4];

        // Compiled MESA `26.4.1` Fortran oracle
        // (`benchmarks/fortran_mesa/colors_history_oracle/gen_colors_history_oracle.f90`:
        // `use math_lib, only: log10` + `get_XYZ(0.6901d0, 0.2898d0)` +
        // `data_for_colors_history_columns`).
        let star_expected = [
            ("Mag_bol", 0x401d_2348_b0d5_3efd_u64),
            ("Flux_bol", 0x3f53_fb5e_e6c3_83b9_u64),
            ("Interp_rad", 0x3fa1_ca67_d290_1f01_u64),
            ("B", 0xc010_8008_2d79_a3a2_u64),
            ("I", 0xc012_9da9_3299_6c1d_u64),
            ("J", 0xc013_3d41_8180_ff4c_u64),
            ("M", 0xc013_f421_559c_e59c_u64),
            ("R", 0xc012_0574_2369_38e3_u64),
            ("U", 0xc00e_39dc_2246_d9a1_u64),
            ("V", 0xc011_557f_a0bd_48de_u64),
        ];
        assert_history_row_hex_zero_ulp(&model, &star_expected, "crmath_star");
    });
}

fn load_builtin_colors_context(
    cc: &ColorsControls,
) -> Arc<spyres_colors::ColorsContext> {
    Arc::new(
        spyres_colors::ColorsContext::load(
            &spyres_colors::ColorsLoadConfig {
                instrument: &cc.instrument,
                stellar_atm: &cc.stellar_atm,
                vega_sed: &cc.vega_sed,
                mag_system: &cc.mag_system,
                distance: cc.distance,
                z_over_x_ref: cc.z_over_x_ref,
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                // No MESA tree under this root: the default paths read the
                // packaged MESA 26.4.1 files (`spyres_colors::mesa_data`).
                mesa_dir: "/nonexistent-mesa-root",
            },
            None,
        )
        .expect("load builtin colors context"),
    )
}

#[test]
fn test_colors_context_m_div_h_crmath_log10_matches_mesa_oracle() {
    // Direct `ColorsContext::eval_and_maybe_write_csv` check where
    // `log10((0.0201 / 0.6934) / z_over_x_ref)` (`star/private/history.f90:285`)
    // differs by 1 ULP between `crmath` (`__crmath_MOD_log10_r_dp_` in
    // `libstar.a(history.o)`, shifting `Interp_rad` by 30 ULP) and `libm`,
    // matching compiled MESA `26.4.1` Fortran
    // (`benchmarks/fortran_mesa/colors_history_oracle/gen_colors_history_oracle.f90`).
    with_numerics_mode(NumericsMode::Strict, || {
        let g0 = 115.0_f64;
        let r0 = 40.0 * R_SUN;
        let ratio = (0.0201_f64 / 0.6934_f64) / Z_OVER_X_REF_GS98;
        assert_ne!(
            spyres_math::log10(ratio).to_bits(),
            spyres_math::libm_log10(ratio).to_bits(),
        );
        let cc = ColorsControls {
            use_colors: true,
            ..ColorsControls::default()
        };
        let c_ctx = load_builtin_colors_context(&cc);
        let out = c_ctx
            .eval_and_maybe_write_csv(
                7175.0,
                spyres_math::log10(g0),
                0.6934,
                0.0201,
                r0,
                1,
                false,
            )
            .expect("eval colors");
        assert_eq!(out.mag_bol.to_bits(), 0x401d_2348_1a77_8b87_u64);
        assert_eq!(out.flux_bol.to_bits(), 0x3f53_fb61_9a99_7618_u64);
        assert_eq!(out.interp_rad.to_bits(), 0x3fa2_1f28_14e1_378d_u64);
        assert_ne!(out.interp_rad.to_bits(), 0x3fa2_1f28_14e1_376f_u64);
        let filter_expected = [
            ("B", 0xc010_800d_58d5_2392_u64),
            ("I", 0xc012_9d88_1364_956b_u64),
            ("J", 0xc013_3d2a_f13d_a70f_u64),
            ("M", 0xc013_f418_2748_d433_u64),
            ("R", 0xc012_054b_939c_15e2_u64),
            ("U", 0xc00e_3a42_1130_2fe4_u64),
            ("V", 0xc011_555f_c317_fb70_u64),
        ];
        assert_eq!(c_ctx.filters.len(), filter_expected.len());
        for ((filter, &got), (exp_name, exp_bits)) in c_ctx
            .filters
            .iter()
            .zip(out.filter_mags.iter())
            .zip(filter_expected)
        {
            assert_eq!(filter.name.as_str(), exp_name);
            assert_eq!(
                got.to_bits(),
                exp_bits,
                "ColorsContext {} mismatch: got 0x{:016x}, \
                 expected 0x{exp_bits:016x}",
                filter.name,
                got.to_bits()
            );
        }
    });
}

#[test]
fn test_colors_rejects_missing_net_and_bad_photosphere_cell() {
    let dir = TempDirGuard::new("colors_invalid_inputs");
    fs::write(dir.path().join("history_columns.list"), "model_number\n")
        .expect("write list");

    let valid = solar_surface_model(ColorsControls {
        use_colors: true,
        ..ColorsControls::default()
    });
    let specs = resolve_star_history_columns(&valid, Some(dir.path()))
        .expect("resolve colors columns");
    let valid_ctx =
        StepReportContext::compute(&valid).expect("StepReportContext::compute");

    // (a) Netless model (`species == 0`, `xa` empty) errors explicitly
    // (`star/private/history.f90:285`).
    let mut netless = StarModel::new(
        2,
        vec![],
        StarJobControls::default(),
        StarControls {
            colors: ColorsControls {
                use_colors: true,
                ..ColorsControls::default()
            },
            ..StarControls::default()
        },
    );
    netless.t = valid.t.clone();
    netless.r = valid.r.clone();
    netless.m = valid.m.clone();
    netless.grav = valid.grav.clone();
    netless.dq = valid.dq.clone();
    netless.opacity = valid.opacity.clone();
    netless.rho = valid.rho.clone();
    netless.lum = valid.lum.clone();
    let err = evaluate_star_history_row_with_ctx(&netless, &specs, &valid_ctx)
        .expect_err("netless model must fail explicitly");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");

    // (b) Out-of-range `photosphere_cell_k` (`0` and `nz + 1`) errors rather
    // than clamping (`star/private/history.f90:285`).
    for bad_k in [0_usize, valid.nz + 1] {
        let mut bad_ctx = valid_ctx.clone();
        bad_ctx.phot.cell_k_1based = bad_k;
        let err = evaluate_star_history_row_with_ctx(&valid, &specs, &bad_ctx)
            .expect_err("out-of-range photosphere_cell_k must fail");
        assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");
    }
}

#[test]
fn test_colors_passes_nonpositive_grav_to_log10_and_rejects_bad_color_band() {
    let dir = TempDirGuard::new("colors_grav_and_band");
    fs::write(dir.path().join("history_columns.list"), "model_number\n")
        .expect("write list");

    let valid = solar_surface_model(ColorsControls {
        use_colors: true,
        ..ColorsControls::default()
    });
    let specs = resolve_star_history_columns(&valid, Some(dir.path()))
        .expect("resolve colors columns");
    let valid_ctx =
        StepReportContext::compute(&valid).expect("StepReportContext::compute");
    let c_ctx = load_builtin_colors_context(&valid.controls.colors);

    // `grav(1) <= 0` is NOT intercepted: `g_surf` passes straight to
    // `log10(g_surf)` (`star/private/history.f90:292`), yielding IEEE `-inf`/`NaN`.
    let phot_x = valid.xa[0].clamp(0.0, 1.0);
    let phot_y = valid.xa[1].clamp(0.0, 1.0);
    let phot_z = (1.0 - (phot_x + phot_y)).clamp(0.0, 1.0);
    for bad_g in [0.0_f64, -1.0_f64] {
        let mut m_bad_g = valid.clone();
        m_bad_g.grav = vec![bad_g, valid.grav[1]];
        let ctx_bad_g = StepReportContext::compute(&m_bad_g)
            .expect("StepReportContext::compute");
        let row_res =
            evaluate_star_history_row_with_ctx(&m_bad_g, &specs, &ctx_bad_g);
        let direct_res = c_ctx.eval_and_maybe_write_csv(
            valid.t[0],
            spyres_math::log10(bad_g),
            phot_x,
            phot_z,
            valid.r[0],
            valid.model_number,
            false,
        );
        match (row_res, direct_res) {
            (Ok(row), Ok(direct)) => {
                let mag_bol = row
                    .iter()
                    .find(|(k, _)| k == "Mag_bol")
                    .expect("Mag_bol")
                    .1
                    .as_f64();
                let interp_rad = row
                    .iter()
                    .find(|(k, _)| k == "Interp_rad")
                    .expect("Interp_rad")
                    .1
                    .as_f64();
                assert_eq!(mag_bol.to_bits(), direct.mag_bol.to_bits());
                assert_eq!(interp_rad.to_bits(), direct.interp_rad.to_bits());
            }
            (Err(e_row), Err(e_dir)) => {
                assert!(
                    e_row.to_string().contains(&e_dir.to_string()),
                    "unexpected mismatch: row={e_row} vs direct={e_dir}"
                );
            }
            (row_res, direct_res) => panic!(
                "row vs direct Result mismatch for grav={bad_g}: \
                 row={row_res:?} vs direct={direct_res:?}"
            ),
        }
    }

    // Out-of-range `HistoryColumnSpec::ColorBand` errors explicitly instead of `-1.0`.
    let bad_band_specs = vec![HistoryColumnSpec::ColorBand(
        c_ctx.clone(),
        c_ctx.filters.len(),
    )];
    let err =
        evaluate_star_history_row_with_ctx(&valid, &bad_band_specs, &valid_ctx)
            .expect_err("out-of-range ColorBand index must fail explicitly");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");
}
