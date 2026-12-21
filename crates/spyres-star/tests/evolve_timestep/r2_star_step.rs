// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` `0-ULP` oracle tests for `star__step` routines (`#1574`,
//! tracks `#1100`): `star/private/hydro_rotation.f90` and
//! `star/private/timestep.f90`.
//!
//! Reference rows come from
//! `benchmarks/fortran_mesa/star_step_r2_oracles/gen_star_step_r2_oracles.f90`
//! (recipe `benchmarks/fortran_mesa/recipes/star_step_r2_oracles.toml`), which
//! calls the compiled MESA `26.4.1` routines. Every `in` row is set on the
//! SPYRES side from its bits, every `out` row is compared with `to_bits()`,
//! and each test asserts that it consumed every row of its case prefix.
//! `every_row_belongs_to_a_test` asserts that the prefixes cover the file.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::field_reassign_with_default,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

mod oracle {
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// The committed MESA `26.4.1` reference rows.
    const TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_step_r2_oracles/mesa_26_4_1_star_step_r2_oracles.tsv"
));

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Part {
        Real(u64),
        Int(i64),
    }

    #[derive(Debug)]
    struct Row {
        case: String,
        role: String,
        field: String,
        part: Part,
    }

    /// Parsed oracle rows with consumption tracking.
    pub(crate) struct Oracle {
        rows: Vec<Row>,
        index: HashMap<(String, String, String), usize>,
        used: RefCell<Vec<bool>>,
        mismatches: RefCell<Vec<String>>,
    }

    impl Oracle {
        /// Parses the TSV, checking its MESA `26.4.1` provenance header.
        pub(crate) fn load() -> Self {
            let mut rows = Vec::new();
            let mut index = HashMap::new();
            let mut header = [false; 4];
            let mut saw_columns = false;
            for line in TSV.lines() {
                if let Some(h) = line.strip_prefix("# ") {
                    if let Some(v) = h.strip_prefix("mesa_version: ") {
                        assert_eq!(v, "r26.4.1", "mesa_version header");
                        header[0] = true;
                    } else if let Some(v) = h.strip_prefix("mesasdk_version: ")
                    {
                        assert!(v.contains("x86_64-linux-26.6.1"), "sdk {v}");
                        header[1] = true;
                    } else if let Some(v) = h.strip_prefix("math_backend: ") {
                        assert_eq!(v, "CRMATH", "math_backend header");
                        header[2] = true;
                    } else if let Some(v) = h.strip_prefix("compiler: ") {
                        assert!(
                            v.contains("GCC version 15.2.0"),
                            "compiler {v}"
                        );
                        header[3] = true;
                    }
                    continue;
                }
                if line.starts_with("case_id\t") {
                    saw_columns = true;
                    continue;
                }
                assert!(!line.trim().is_empty(), "blank oracle row");
                let cols: Vec<&str> = line.split('\t').collect();
                assert_eq!(cols.len(), 6, "malformed oracle row: {line}");
                let part = match cols[3] {
                    "val" => {
                        let hex = cols[4]
                            .strip_prefix("0x")
                            .unwrap_or_else(|| panic!("hex column: {line}"));
                        assert_eq!(hex.len(), 16, "Z16.16 hex: {line}");
                        Part::Real(
                            u64::from_str_radix(hex, 16)
                                .unwrap_or_else(|e| panic!("{e}: {line}")),
                        )
                    }
                    "int" => {
                        assert_eq!(cols[4], "-", "int hex column: {line}");
                        Part::Int(
                            cols[5]
                                .parse()
                                .unwrap_or_else(|e| panic!("{e}: {line}")),
                        )
                    }
                    other => panic!("unknown part {other}: {line}"),
                };
                assert!(
                    cols[1] == "in" || cols[1] == "out",
                    "unknown role: {line}"
                );
                let key = (
                    cols[0].to_owned(),
                    cols[1].to_owned(),
                    cols[2].to_owned(),
                );
                let prev = index.insert(key, rows.len());
                assert!(prev.is_none(), "duplicate oracle row: {line}");
                rows.push(Row {
                    case: cols[0].to_owned(),
                    role: cols[1].to_owned(),
                    field: cols[2].to_owned(),
                    part,
                });
            }
            assert!(header.iter().all(|&h| h), "provenance header incomplete");
            assert!(saw_columns, "column header missing");
            assert!(!rows.is_empty(), "no oracle rows");
            let n = rows.len();
            Self {
                rows,
                index,
                used: RefCell::new(vec![false; n]),
                mismatches: RefCell::new(Vec::new()),
            }
        }

        fn take(&self, case: &str, role: &str, field: &str) -> Part {
            let key = (case.to_owned(), role.to_owned(), field.to_owned());
            let i = *self.index.get(&key).unwrap_or_else(|| {
                panic!("no oracle row {case} {role} {field}")
            });
            self.used.borrow_mut()[i] = true;
            self.rows[i].part
        }

        /// Whether `case` has a row `role`/`field` (does not consume it).
        #[allow(dead_code)]
        pub(crate) fn has(&self, case: &str, role: &str, field: &str) -> bool {
            self.index.contains_key(&(
                case.to_owned(),
                role.to_owned(),
                field.to_owned(),
            ))
        }

        /// Real `in` row.
        pub(crate) fn input(&self, case: &str, field: &str) -> f64 {
            match self.take(case, "in", field) {
                Part::Real(b) => f64::from_bits(b),
                Part::Int(_) => panic!("{case} in {field} is an int row"),
            }
        }

        /// Integer `in` row.
        pub(crate) fn input_int(&self, case: &str, field: &str) -> i64 {
            match self.take(case, "in", field) {
                Part::Int(v) => v,
                Part::Real(_) => panic!("{case} in {field} is a real row"),
            }
        }

        /// Logical `in` row (`0` or `1`).
        pub(crate) fn input_bool(&self, case: &str, field: &str) -> bool {
            match self.input_int(case, field) {
                0 => false,
                1 => true,
                v => panic!("{case} in {field} is not a logical: {v}"),
            }
        }

        /// Compares `got` with the real `out` row bit for bit.
        pub(crate) fn expect(&self, case: &str, field: &str, got: f64) {
            match self.take(case, "out", field) {
                Part::Real(want) => {
                    if got.to_bits() != want {
                        self.mismatches.borrow_mut().push(format!(
                        "{case} {field}: got {got:.17e} (0x{:016X}), MESA {:.17e} (0x{want:016X})",
                        got.to_bits(),
                        f64::from_bits(want),
                    ));
                    }
                }
                Part::Int(_) => panic!("{case} out {field} is an int row"),
            }
        }

        /// Compares `got` with the integer `out` row.
        #[allow(dead_code)]
        pub(crate) fn expect_int(&self, case: &str, field: &str, got: i64) {
            match self.take(case, "out", field) {
                Part::Int(want) => {
                    if got != want {
                        self.mismatches.borrow_mut().push(format!(
                            "{case} {field}: got {got}, MESA {want}"
                        ));
                    }
                }
                Part::Real(_) => panic!("{case} out {field} is a real row"),
            }
        }

        /// Compares `got` with a logical `out` row.
        #[allow(dead_code)]
        pub(crate) fn expect_bool(&self, case: &str, field: &str, got: bool) {
            self.expect_int(case, field, i64::from(got));
        }

        /// Distinct case ids starting with `prefix`, in file order.
        pub(crate) fn cases_with_prefix(&self, prefix: &str) -> Vec<String> {
            let mut out: Vec<String> = Vec::new();
            for r in &self.rows {
                if r.case.starts_with(prefix) && out.last() != Some(&r.case) {
                    assert!(
                        !out.contains(&r.case),
                        "case {} not contiguous",
                        r.case
                    );
                    out.push(r.case.clone());
                }
            }
            assert!(!out.is_empty(), "no oracle cases with prefix {prefix}");
            out
        }

        /// Fails on any recorded mismatch, and on any row of `prefix` not read.
        pub(crate) fn finish(&self, prefix: &str) {
            let used = self.used.borrow();
            let unread: Vec<String> = self
                .rows
                .iter()
                .zip(used.iter())
                .filter(|(r, &u)| r.case.starts_with(prefix) && !u)
                .map(|(r, _)| format!("{} {} {}", r.case, r.role, r.field))
                .collect();
            let mism = self.mismatches.borrow();
            assert!(
                mism.is_empty(),
                "{} of the {prefix} rows differ from MESA 26.4.1:\n{}",
                mism.len(),
                mism.join("\n")
            );
            assert!(
                unread.is_empty(),
                "{} {prefix} oracle rows were not consumed:\n{}",
                unread.len(),
                unread.join("\n")
            );
            let n = self
                .rows
                .iter()
                .filter(|r| r.case.starts_with(prefix))
                .count();
            assert!(n > 0, "no oracle rows with prefix {prefix}");
        }

        /// Asserts every row's case id starts with exactly one of `prefixes`.
        pub(crate) fn assert_prefixes_cover(&self, prefixes: &[&str]) {
            for r in &self.rows {
                let n =
                    prefixes.iter().filter(|p| r.case.starts_with(*p)).count();
                assert_eq!(
                    n, 1,
                    "row {} {} {} matches {n} test prefixes",
                    r.case, r.role, r.field
                );
            }
        }
    }
}
mod mix_misc {
    use spyres_chem::NuclideCatalog;
    use spyres_const::{MixingType, M_SUN, STANDARD_CGRAV};
    use spyres_star::evolve::evolve::set_age;
    use spyres_star::io::report::scalars::{
        gravity_darkening_l_coeff, gravity_darkening_teff_coeff,
    };
    use spyres_star::mix::mix_info::set_gradt_excess_alpha;
    use spyres_star::mix::overshoot::{
        add_overshooting, eval_conv_bdy_hp, eval_conv_bdy_k, eval_conv_bdy_r,
        eval_over_bdy_params, eval_overshoot_exp, eval_overshoot_step,
    };
    use spyres_star::{StarControls, StarJobControls, StarModel};

    use super::oracle::Oracle;

    const NZ: usize = 8;
    fn basic_net_ids() -> [usize; 8] {
        let cat = NuclideCatalog::builtin_ref();
        ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"].map(|name| {
            cat.get_nuclide_index(name)
                .unwrap_or_else(|| panic!("missing nuclide {name}"))
        })
    }

    fn overshoot_model(o: &Oracle, case: &str) -> StarModel {
        let mut ctrl = StarControls::default();
        ctrl.initial_mass = o.input(case, "star_mass");
        ctrl.mixing_length_alpha = 2.0;
        ctrl.mix_wind
            .limit_overshoot_hp_using_size_of_convection_zone =
            o.input_bool(case, "limit_hp");
        ctrl.mix_wind.overshoot_alpha = o.input(case, "overshoot_alpha");
        ctrl.mix_wind.overshoot_brunt_b_max =
            o.input(case, "overshoot_brunt_B_max");
        ctrl.calculate_brunt_b = o.input_bool(case, "calculate_Brunt_B");
        ctrl.calculate_brunt_n2 = o.input_bool(case, "calculate_Brunt_N2");
        ctrl.mix_wind.overshoot_d_min = o.input(case, "overshoot_D_min");
        ctrl.mix_wind.min_overshoot_q = 0.0;

        let mut m =
            StarModel::new(NZ, vec![1], StarJobControls::default(), ctrl);
        m.mstar = o.input(case, "xmstar");
        m.xmstar = m.mstar;
        m.m_center = 0.0;
        m.r_center = 0.0;

        let mut qq = 1.0_f64;
        for k in 0..NZ {
            let kf = k + 1;
            m.dq[k] = o.input(case, &format!("dq{kf}"));
            m.dm[k] = m.xmstar * m.dq[k];
            m.q[k] = qq;
            qq -= m.dq[k];
            m.m[k] = m.xmstar * m.q[k];
            m.r[k] = o.input(case, &format!("r{kf}"));
            m.rho[k] = o.input(case, &format!("rho{kf}"));
            m.ln_peos[k] = o.input(case, &format!("lnPeos{kf}"));
            m.lnd[k] = o.input(case, &format!("lnd{kf}"));
            m.cgrav[k] = o.input(case, &format!("cgrav{kf}"));
            m.scale_height[k] = o.input(case, &format!("scale_height{kf}"));
            m.aux.mixing.alpha_mlt[k] = 2.0;
            m.aux.mixing.mlt_mixing_length[k] =
                o.input(case, &format!("mlt_mixing_length{kf}"));
            m.conv_vel[k] = o.input(case, &format!("conv_vel{kf}"));
            m.d_mix[k] = o.input(case, &format!("D_mix{kf}"));
            m.aux.mixing.cdc[k] = 0.0;
            m.mixing_type[k] = if m.d_mix[k] > 0.0 {
                MixingType::ConvectiveMixing
            } else {
                MixingType::NoMixing
            };
            m.aux.mixing.cz_bdy_dq[k] =
                o.input(case, &format!("cz_bdy_dq{kf}"));
            m.aux.mixing.unsmoothed_brunt_b[k] =
                o.input(case, &format!("unsmoothed_brunt_B{kf}"));
        }

        // Two boundaries:
        // 0 (MESA i=1): loc=2 (MESA 3), top=true, burn_H=true
        // 1 (MESA i=2): loc=5 (MESA 6), top=false, nonburn
        m.aux.mixing.conv_bdy_loc = vec![2, 5];
        m.aux.mixing.top_conv_bdy = vec![true, false];
        m.aux.mixing.conv_bdy_q =
            vec![o.input(case, "conv_bdy_q1"), o.input(case, "conv_bdy_q2")];
        m.aux.mixing.burn_h_conv_region = vec![true, false];
        m.aux.mixing.burn_he_conv_region = vec![false, false];
        m.aux.mixing.burn_z_conv_region = vec![false, false];
        m
    }

    pub(crate) fn run_overshoot(o: &Oracle) {
        for case in o.cases_with_prefix("ov_utils_") {
            let m = overshoot_model(o, &case);
            for i in 0..2 {
                let i_f = i + 1;
                let k_cb = eval_conv_bdy_k(&m, i).expect("eval_conv_bdy_k");
                let r_cb = eval_conv_bdy_r(&m, i).expect("eval_conv_bdy_r");
                let hp_cb = eval_conv_bdy_hp(&m, i).expect("eval_conv_bdy_hp");
                let (k_ob, r_ob, d_ob, vc_ob) =
                    eval_over_bdy_params(&m, i, 0.05)
                        .expect("eval_over_bdy_params");
                o.expect_int(&case, &format!("k_cb_{i_f}"), (k_cb + 1) as i64);
                o.expect(&case, &format!("r_cb_{i_f}"), r_cb);
                o.expect(&case, &format!("Hp_cb_{i_f}"), hp_cb);
                o.expect_int(&case, &format!("k_ob_{i_f}"), (k_ob + 1) as i64);
                o.expect(&case, &format!("r_ob_{i_f}"), r_ob);
                o.expect(&case, &format!("D_ob_{i_f}"), d_ob);
                o.expect(&case, &format!("vc_ob_{i_f}"), vc_ob);
            }
        }

        let case_oz = "ov_bdy_onezero";
        let mut m_oz = overshoot_model(o, case_oz);
        m_oz.conv_vel[3] = 0.0;
        let (k_ob1, r_ob1, d_ob1, vc_ob1) =
            eval_over_bdy_params(&m_oz, 0, 0.05).expect("onezero(1)");
        o.expect_int(case_oz, "k_ob_1", (k_ob1 + 1) as i64);
        o.expect(case_oz, "r_ob_1", r_ob1);
        o.expect(case_oz, "D_ob_1", d_ob1);
        o.expect(case_oz, "vc_ob_1", vc_ob1);
        m_oz.conv_vel[4] = 0.0;
        let (k_ob2, r_ob2, d_ob2, vc_ob2) =
            eval_over_bdy_params(&m_oz, 1, 0.05).expect("onezero(2)");
        o.expect_int(case_oz, "k_ob_2", (k_ob2 + 1) as i64);
        o.expect(case_oz, "r_ob_2", r_ob2);
        o.expect(case_oz, "D_ob_2", d_ob2);
        o.expect(case_oz, "vc_ob_2", vc_ob2);

        for case in o.cases_with_prefix("ov_profiles_") {
            let mut m = overshoot_model(o, &case);
            m.override_controls_with("test:r2_star_step", "test setup", |__cfg| {
                let s = &mut __cfg.mix_wind.overshoot_sets[0];
                s.f = 0.25;
                s.f0 = 0.05;
                s.d0 = 1.0e6;
                s.delta0 = 1.0;
                s.mass_full_on = 2.0;
                s.mass_full_off = 1.2;
            }).unwrap();

            let mut d_arr = vec![0.0_f64; NZ];
            let mut vc_arr = vec![0.0_f64; NZ];
            let (ka_e, kb_e) =
                eval_overshoot_exp(&m, 0, 0, &mut d_arr, &mut vc_arr)
                    .expect("eval_overshoot_exp");
            o.expect_int(&case, "exp_ka", (ka_e + 1) as i64);
            o.expect_int(&case, "exp_kb", (kb_e + 1) as i64);
            for k in (kb_e..=ka_e).rev() {
                let kf = k + 1;
                o.expect(&case, &format!("exp_D{kf}"), d_arr[k]);
                o.expect(&case, &format!("exp_vc{kf}"), vc_arr[k]);
            }

            d_arr.fill(0.0);
            vc_arr.fill(0.0);
            let (ka_s, kb_s) =
                eval_overshoot_step(&m, 1, 0, &mut d_arr, &mut vc_arr)
                    .expect("eval_overshoot_step");
            o.expect_int(&case, "step_ka", (ka_s + 1) as i64);
            o.expect_int(&case, "step_kb", (kb_s + 1) as i64);
            for k in ka_s..=kb_s {
                let kf = k + 1;
                o.expect(&case, &format!("step_D{kf}"), d_arr[k]);
                o.expect(&case, &format!("step_vc{kf}"), vc_arr[k]);
            }
        }

        for case in o.cases_with_prefix("ov_add_") {
            let mut m = overshoot_model(o, &case);
            m.override_controls_with("test:r2_star_step", "test setup", |__cfg| {
                let s0 = &mut __cfg.mix_wind.overshoot_sets[0];
                s0.scheme = String::from("exponential");
                s0.zone_type = String::from("burn_H");
                s0.zone_loc = String::from("core");
                s0.bdy_loc = String::from("top");
                s0.f = 0.25;
                s0.f0 = 0.05;
                s0.d0 = 0.0;
                s0.delta0 = 1.0;

                let s1 = &mut __cfg.mix_wind.overshoot_sets[1];
                s1.scheme = String::from("step");
                s1.zone_type = String::from("nonburn");
                s1.zone_loc = String::from("shell");
                s1.bdy_loc = String::from("bottom");
                s1.f = 0.25;
                s1.f0 = 0.05;
                s1.d0 = 1.0e6;
                s1.delta0 = 0.5;
            }).unwrap();
            add_overshooting(&mut m).expect("add_overshooting");
            for k in 0..NZ {
                let kf = k + 1;
                o.expect(&case, &format!("D_mix{kf}"), m.d_mix[k]);
                o.expect(&case, &format!("cdc{kf}"), m.aux.mixing.cdc[k]);
                o.expect(&case, &format!("conv_vel{kf}"), m.conv_vel[k]);
                o.expect_int(
                    &case,
                    &format!("mixing_type{kf}"),
                    i64::from(m.mixing_type[k] as i32),
                );
                o.expect(
                    &case,
                    &format!("cz_bdy_dq{kf}"),
                    m.aux.mixing.cz_bdy_dq[k],
                );
            }
        }
    }

    pub(crate) fn run_gravity_darkening(o: &Oracle) {
        for case in o.cases_with_prefix("gd_pt_") {
            let omega = o.input(&case, "omega");
            let incl = o.input(&case, "inclination");
            o.expect(
                &case,
                "Teff_coeff",
                gravity_darkening_teff_coeff(omega, incl),
            );
            o.expect(&case, "L_coeff", gravity_darkening_l_coeff(omega, incl));
        }
    }

    pub(crate) fn run_turb_excess(o: &Oracle) {
        for case in o.cases_with_prefix("ti_alpha_") {
            let mut ctrl = StarControls::default();
            ctrl.mix_wind.okay_to_reduce_gradt_excess =
                o.input_bool(&case, "okay_to_reduce");
            ctrl.mix_wind.gradt_excess_max_center_h1 = 0.5;
            ctrl.mix_wind.gradt_excess_min_center_he4 = 0.1;
            ctrl.mix_wind.gradt_excess_lambda1 = o.input(&case, "lambda1");
            ctrl.mix_wind.gradt_excess_beta1 = 0.35;
            ctrl.mix_wind.gradt_excess_lambda2 = 0.5;
            ctrl.mix_wind.gradt_excess_beta2 = 0.25;
            ctrl.mix_wind.gradt_excess_dlambda = 0.1;
            ctrl.mix_wind.gradt_excess_dbeta = 0.1;
            ctrl.mix_wind.gradt_excess_age_fraction = 0.9;
            ctrl.mix_wind.gradt_excess_max_change =
                o.input(&case, "max_change");

            let ids = basic_net_ids();
            let mut m = StarModel::new(
                NZ,
                ids.to_vec(),
                StarJobControls::default(),
                ctrl,
            );
            m.generations = o.input_int(&case, "generations") as u8;
            m.aux.mixing.gradt_excess_alpha_old = o.input(&case, "alpha_old");

            for k in 0..NZ {
                let kf = k + 1;
                m.pgas[k] = o.input(&case, &format!("Pgas{kf}"));
                m.peos[k] = o.input(&case, &format!("Peos{kf}"));
                m.t[k] = o.input(&case, &format!("T{kf}"));
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.dm_bar[k] = o.input(&case, &format!("dm_bar{kf}"));
                m.m_grav[k] = o.input(&case, &format!("m_grav{kf}"));
                m.cgrav[k] = o.input(&case, &format!("cgrav{kf}"));
                m.xa[k * ids.len()] = o.input(&case, &format!("xh1_{kf}"));
                m.xa[k * ids.len() + 2] = o.input(&case, &format!("xhe4_{kf}"));
            }
            let xa1_nz = o.input(&case, "xa1_nz");
            assert_eq!(
                m.xa[(NZ - 1) * ids.len()].to_bits(),
                xa1_nz.to_bits(),
                "{case} xa1_nz"
            );
            m.aux.mixing.gradt_excess_min_beta = -1.0;
            m.aux.mixing.gradt_excess_max_lambda = -1.0;
            let _ = (M_SUN, STANDARD_CGRAV);
            set_gradt_excess_alpha(&mut m).expect("set_gradT_excess_alpha");
            o.expect(&case, "alpha", m.aux.mixing.gradt_excess_alpha);
            o.expect(&case, "min_beta", m.aux.mixing.gradt_excess_min_beta);
            o.expect(&case, "max_lambda", m.aux.mixing.gradt_excess_max_lambda);
        }
    }

    pub(crate) fn run_evolve_age(o: &Oracle) {
        for case in o.cases_with_prefix("ev_age_") {
            let mut m = StarModel::new(
                NZ,
                vec![1],
                StarJobControls::default(),
                StarControls::default(),
            );
            let age = o.input(&case, "age");
            set_age(&mut m, age);
            o.expect(&case, "time", m.time_sec);
            o.expect(&case, "star_age", m.star_age);
        }
    }
}
mod mix_info {
    use spyres_chem::NuclideCatalog;
    use spyres_const::{MixingType, LN10};
    use spyres_star::diffusion::element::finish_element_diffusion;
    use spyres_star::diffusion::procs::{
        fix_negative_masses, fix_single_point_extremes,
        fix_species_conservation, fixup, get1_dx_dm, get_limit_coeffs,
        redistribute_mass, set_new_xa,
    };
    use spyres_star::hydro::vars::switch_to_radiative;
    use spyres_star::mix::mix_info::{
        close_convection_gaps, close_semiconvection_gaps,
        close_thermohaline_gaps, compute_convection_sigmas, do_mix_envelope,
        eval_dxdt_mix, set_cz_bdy_mass, set_cz_boundary_info,
        set_mixing_info_with_skip,
    };
    use spyres_star::{StarControls, StarJobControls, StarModel};

    use super::oracle::Oracle;

    const NZ: usize = 8;
    const NSP: usize = 8;
    const NZD: usize = 6;
    const NCD: usize = 3;
    const MD: usize = 4;

    fn basic_net_ids() -> [usize; 8] {
        let cat = NuclideCatalog::builtin_ref();
        ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"].map(|name| {
            cat.get_nuclide_index(name)
                .unwrap_or_else(|| panic!("missing nuclide {name}"))
        })
    }

    pub(crate) fn run_mix_info(o: &Oracle) {
        let ids = basic_net_ids();
        let ih = 0_usize;
        let ihe = 2_usize;
        let ic = 3_usize;

        for case in o.cases_with_prefix("mx_setmix_") {
            let mut ctrl = StarControls::default();
            ctrl.initial_mass = 2.0;
            ctrl.remove_mixing_glitches = true;
            ctrl.mix_wind.okay_to_remove_mixing_singleton = true;
            ctrl.mix_wind.clip_d_limit = 1.0e-4;
            let disable_gaps = o.input_bool(&case, "disable_gaps");
            ctrl.mix_wind.min_convective_gap =
                if disable_gaps { -1.0 } else { 0.2 };
            ctrl.mix_wind.min_thermohaline_gap = 0.2;
            ctrl.mix_wind.min_semiconvection_gap =
                if disable_gaps { -1.0 } else { 0.2 };
            ctrl.mix_wind.min_thermohaline_dropout = 1.0e2;
            ctrl.mix_wind.max_dropout_gradl_sub_grada = 1.0e-2;
            ctrl.mix_wind.remove_embedded_semiconvection = true;
            ctrl.mix_wind.prune_bad_cz_min_hp_height = 0.0;
            ctrl.mix_wind.prune_bad_cz_min_log_eps_nuc = -99.0;
            ctrl.mix_wind.t_mix_limit = o.input(&case, "T_mix_limit");
            ctrl.mix_wind.set_min_d_mix = o.input_bool(&case, "set_min_D_mix");
            ctrl.min_d_mix = 1.0e3;
            ctrl.mix_wind.min_center_ye_for_min_d_mix = 0.1;
            ctrl.mix_wind.mass_upper_limit_for_min_d_mix = 1.8;
            ctrl.mix_wind.mass_lower_limit_for_min_d_mix = 0.1;
            ctrl.mix_wind.set_min_d_mix_below_tmax = false;
            ctrl.mix_wind.set_min_d_mix_in_h_he =
                o.input_bool(&case, "set_min_D_mix_in_H_He");
            ctrl.mix_wind.min_d_mix_in_h_he = 5.0e2;
            let skip_cz = o.input_bool(&case, "skip_cz");
            if skip_cz {
                ctrl.mix_wind.d_mix_zero_region_bottom_q = 0.35;
                ctrl.mix_wind.d_mix_zero_region_top_q = 0.48;
                ctrl.mix_wind.dq_d_mix_zero_at_h_he_crossover = 0.05;
                ctrl.mix_wind.dq_d_mix_zero_at_h_c_crossover = 0.05;
            } else {
                ctrl.mix_wind.d_mix_zero_region_bottom_q = 1.0e99;
                ctrl.mix_wind.d_mix_zero_region_top_q = -1.0e99;
                ctrl.mix_wind.dq_d_mix_zero_at_h_he_crossover = 0.0;
                ctrl.mix_wind.dq_d_mix_zero_at_h_c_crossover = 0.0;
            }

            let mut m = StarModel::new(
                NZ,
                ids.to_vec(),
                StarJobControls::default(),
                ctrl,
            );
            m.xmstar = o.input(&case, "xmstar");
            m.mstar = m.xmstar;
            m.m_center = 0.0;
            m.r_center = 0.0;
            m.aux.eps_nuc_categories.resize(NZ, [0.0; 24]);
            m.aux.mixing.grada_face.resize(NZ, 0.0);

            for k in 0..NZ {
                let kf = k + 1;
                m.dq[k] = o.input(&case, &format!("dq{kf}"));
                m.dm[k] = o.input(&case, &format!("dm{kf}"));
                m.q[k] = o.input(&case, &format!("q{kf}"));
                m.m[k] = o.input(&case, &format!("m{kf}"));
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.rho[k] = o.input(&case, &format!("rho{kf}"));
                m.t[k] = o.input(&case, &format!("T{kf}"));
                m.ln_t[k] = spyres_math::log(m.t[k]);
                m.peos[k] = o.input(&case, &format!("Peos{kf}"));
                m.grav[k] = o.input(&case, &format!("grav{kf}"));
                m.scale_height[k] = 2.0e9;
                m.aux.mixing.alpha_mlt[k] = 2.0;
                m.aux.mixing.mlt_mixing_length[k] = 4.0e9;
                m.ye[k] = 0.5;
                m.eps_nuc[k] = 1.0e3;
                m.aux.eps_nuc_categories[k][0] = 6.0e2; // CAT_PP
                m.aux.eps_nuc_categories[k][1] = 2.0e2; // CAT_CNO
                m.aux.eps_nuc_categories[k][2] = 1.0e2; // CAT_3ALF
                m.gradr[k] = o.input(&case, &format!("gradr{kf}"));
                m.gradl[k] = o.input(&case, &format!("gradL{kf}"));
                m.aux.mixing.grada_face[k] =
                    o.input(&case, &format!("grada_face{kf}"));
                m.mlt_d[k] = o.input(&case, &format!("mlt_D{kf}"));
                m.mlt_cdc[k] = o.input(&case, &format!("mlt_cdc{kf}"));
                m.mlt_vc[k] = o.input(&case, &format!("mlt_vc{kf}"));
                let mt_code =
                    o.input_int(&case, &format!("mlt_mixing_type{kf}")) as i32;
                m.aux.mixing.mlt_mixing_type[k] =
                    MixingType::from_code(mt_code).expect("mixing_type");
                let xh1 = o.input(&case, &format!("xh1_{kf}"));
                let xhe4 = o.input(&case, &format!("xhe4_{kf}"));
                let xc12 = o.input(&case, &format!("xc12_{kf}"));
                m.xa[k * NSP + ih] = xh1;
                m.xa[k * NSP + ihe] = xhe4;
                m.xa[k * NSP + ic] = xc12;
                m.xh_mass[k] = xh1;
                m.yhe_mass[k] = xhe4;
            }

            let mut m_sub = m.clone();
            set_mixing_info_with_skip(&mut m, skip_cz)
                .expect("set_mixing_info");

            // Direct subroutine parity against the same MESA oracle state:
            m_sub
                .mixing_type
                .copy_from_slice(&m_sub.aux.mixing.mlt_mixing_type[..NZ]);
            m_sub.d_mix[..NZ].copy_from_slice(&m_sub.mlt_d[..NZ]);
            m_sub.aux.mixing.cdc[..NZ].copy_from_slice(&m_sub.mlt_cdc[..NZ]);
            m_sub.conv_vel[..NZ].copy_from_slice(&m_sub.mlt_vc[..NZ]);
            close_convection_gaps(&mut m_sub).expect("close gaps");
            close_thermohaline_gaps(&mut m_sub).expect("close gaps");
            close_semiconvection_gaps(&mut m_sub).expect("close gaps");
            do_mix_envelope(&mut m_sub);
            set_cz_boundary_info(&mut m_sub).expect("set_cz_boundary_info");
            if !skip_cz {
                let mut m_cz = m.clone();
                set_cz_bdy_mass(&mut m_cz);
                assert_eq!(
                    m_cz.aux.mixing.cz_bot_mass.len(),
                    m.aux.mixing.cz_bot_mass.len()
                );
                for (a, b) in m_cz
                    .aux
                    .mixing
                    .cz_bot_mass
                    .iter()
                    .zip(&m.aux.mixing.cz_bot_mass)
                {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            assert!(m_sub.gradr_ad.len() >= NZ);
            let mut m_rad = m_sub.clone();
            switch_to_radiative(&mut m_rad, 0);
            assert_eq!(m_rad.mlt_d[0].to_bits(), 0.0_f64.to_bits());

            for k in 0..NZ {
                let kf = k + 1;
                o.expect(&case, &format!("D_mix{kf}"), m.d_mix[k]);
                o.expect(&case, &format!("cdc{kf}"), m.aux.mixing.cdc[k]);
                o.expect(&case, &format!("conv_vel{kf}"), m.conv_vel[k]);
                o.expect_int(
                    &case,
                    &format!("mixing_type{kf}"),
                    i64::from(m.mixing_type[k] as i32),
                );
                o.expect(
                    &case,
                    &format!("cz_bdy_dq{kf}"),
                    m.aux.mixing.cz_bdy_dq[k],
                );
            }
            let n_conv = m.aux.mixing.cz_bot_mass.len() as i64;
            o.expect_int(&case, "n_conv_regions", n_conv);
            o.expect_int(
                &case,
                "num_conv_bdy",
                m.aux.mixing.conv_bdy_loc.len() as i64,
            );
            o.expect_int(
                &case,
                "num_mix_bdy",
                m.aux.mixing.mix_bdy_loc.len() as i64,
            );
            for i in 0..m.aux.mixing.cz_bot_mass.len() {
                let if1 = i + 1;
                if !o.has(&case, "out", &format!("cz_bot_mass{if1}")) {
                    continue;
                }
                o.expect(
                    &case,
                    &format!("cz_bot_mass{if1}"),
                    m.aux.mixing.cz_bot_mass[i],
                );
                o.expect(
                    &case,
                    &format!("cz_top_mass{if1}"),
                    m.aux.mixing.cz_top_mass[i],
                );
            }
        }

        for case in o.cases_with_prefix("mx_sigmas_") {
            let mut ctrl = StarControls::default();
            ctrl.mix_factor = 1.0;
            ctrl.sig_term_limit = 1.0e2;
            ctrl.mix_wind.tcenter_max_for_sig_min_factor_full_off = 1.0e8;
            ctrl.mix_wind.tcenter_min_for_sig_min_factor_full_on = 5.0e8;
            ctrl.mix_wind.sig_min_factor_for_high_tcenter = 0.05;
            ctrl.mix_wind.delta_m_upper_for_sig_min_factor =
                1.0 * spyres_const::M_SUN;
            ctrl.mix_wind.delta_m_lower_for_sig_min_factor =
                0.2 * spyres_const::M_SUN;
            ctrl.mix_wind.max_delta_m_to_bdy_for_sig_min_factor = 0.4;

            let mut m = StarModel::new(
                NZ,
                ids.to_vec(),
                StarJobControls::default(),
                ctrl,
            );
            m.xmstar = o.input(&case, "xmstar");
            m.mstar = m.xmstar;
            let dt = o.input(&case, "dt");
            let tc = o.input(&case, "Tc");
            m.t.fill(tc);
            for k in 0..NZ {
                let kf = k + 1;
                m.dq[k] = o.input(&case, &format!("dq{kf}"));
                m.dm[k] = o.input(&case, &format!("dm{kf}"));
                m.q[k] = o.input(&case, &format!("q{kf}"));
                m.m[k] = o.input(&case, &format!("m{kf}"));
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.rho[k] = o.input(&case, &format!("rho{kf}"));
                m.d_mix[k] = o.input(&case, &format!("D_mix{kf}"));
                m.xa[k * NSP] = o.input(&case, &format!("xh1_{kf}"));
                m.xa[k * NSP + 2] = o.input(&case, &format!("xhe4_{kf}"));
            }
            m.aux.mixing.mix_bdy_loc = vec![6, 5, 3, 2];
            m.aux.mixing.top_mix_bdy = vec![false, true, false, true];
            m.aux.mixing.mix_bdy_q = vec![m.q[6], m.q[5], m.q[3], m.q[2]];

            compute_convection_sigmas(&mut m, dt, 1.0, 1.0e2)
                .expect("compute_convection_sigmas");
            for k in 0..NZ {
                let kf = k + 1;
                o.expect(&case, &format!("sig{kf}"), m.sig[k]);
            }
        }

        let case = "mx_dxdtmix_1";
        let mut m = StarModel::new(
            NZ,
            ids.to_vec(),
            StarJobControls::default(),
            StarControls::default(),
        );
        for k in 0..NZ {
            let kf = k + 1;
            m.dm[k] = o.input(case, &format!("dm{kf}"));
            m.sig[k] = o.input(case, &format!("sig{kf}"));
            for j in 0..NSP {
                let jf = j + 1;
                m.xa[k * NSP + j] = o.input(case, &format!("xa_{kf}_{jf}"));
            }
        }
        let dxdt = eval_dxdt_mix(&m);
        for k in 0..NZ {
            let kf = k + 1;
            for j in 0..NSP {
                let jf = j + 1;
                o.expect(case, &format!("dxdt_{kf}_{jf}"), dxdt[k * NSP + j]);
            }
        }
    }

    pub(crate) fn run_diffusion_procs(o: &Oracle) {
        // 1. finish_element_diffusion
        let case_f = "df_finish_1";
        let mut m = StarModel::new(
            NZ,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        for k in 0..NZ {
            let kf = k + 1;
            m.energy_start[k] = o.input(case_f, &format!("energy_start{kf}"));
            m.energy[k] = o.input(case_f, &format!("energy{kf}"));
        }
        let dt = o.input(case_f, "dt");
        finish_element_diffusion(&mut m, dt);
        for k in 0..NZ {
            let kf = k + 1;
            o.expect(
                case_f,
                &format!("eps_diffusion{kf}"),
                m.aux.eps_diffusion[k],
            );
        }

        // 2. get_limit_coeffs
        let case_l = "df_limcoeff_1";
        let g_on = o.input(case_l, "gamma_full_on");
        let g_off = o.input(case_l, "gamma_full_off");
        let t_on = o.input(case_l, "T_full_on");
        let t_off = o.input(case_l, "T_full_off");
        let mut gamma = [0.0_f64; NZD];
        let mut t_arr = [0.0_f64; NZD];
        let mut phase = [0.0_f64; NZD];
        for k in 0..NZD {
            let kf = k + 1;
            gamma[k] = o.input(case_l, &format!("gamma{kf}"));
            t_arr[k] = o.input(case_l, &format!("T{kf}"));
            phase[k] = o.input(case_l, &format!("phase{kf}"));
        }
        let mut lim_face = [0.0_f64; NZD];
        let k_max = get_limit_coeffs(
            0,
            NZD - 1,
            g_on,
            g_off,
            t_on,
            t_off,
            &gamma,
            &t_arr,
            &phase,
            &mut lim_face,
        );
        o.expect_int(case_l, "k_max", (k_max + 1) as i64);
        for k in 0..NZD {
            let kf = k + 1;
            o.expect(case_l, &format!("limit_coeffs_face{kf}"), lim_face[k]);
        }

        // 3. set_new_xa
        let case_s = "df_setnewxa_1";
        let class_id = [0_usize, 0, 1, 1, 2, 2, 2, 2];
        let mut x_init = vec![0.0_f64; NCD * NZD];
        let mut x = vec![0.0_f64; MD * NZD];
        let mut xa = vec![0.0_f64; NSP * NZD];
        for k in 0..NZD {
            let kf = k + 1;
            for j in 0..NCD {
                let jf = j + 1;
                x_init[k * NCD + j] =
                    o.input(case_s, &format!("X_init_{kf}_{jf}"));
                x[k * MD + j] = o.input(case_s, &format!("X_{kf}_{jf}"));
            }
            for j in 0..NSP {
                let jf = j + 1;
                xa[k * NSP + j] = o.input(case_s, &format!("xa_{kf}_{jf}"));
            }
        }
        set_new_xa(0, NZD - 1, NSP, NCD, MD, &class_id, &x_init, &x, &mut xa)
            .expect("set_new_xa");
        for k in 0..NZD {
            let kf = k + 1;
            for j in 0..NSP {
                let jf = j + 1;
                o.expect(case_s, &format!("xa_{kf}_{jf}"), xa[k * NSP + j]);
            }
        }

        // 4. fixup
        let case_fx = "df_fixup_1";
        let mtotal = o.input(case_fx, "mtotal");
        let mut xtotal_init = [0.0_f64; NCD];
        for j in 0..NCD {
            xtotal_init[j] = o.input(case_fx, &format!("xtotal_init{}", j + 1));
        }
        let mut cell_dm = [0.0_f64; NZD];
        let mut lnt = [0.0_f64; NZD];
        let mut x_fx = vec![0.0_f64; MD * NZD];
        for k in 0..NZD {
            let kf = k + 1;
            cell_dm[k] = o.input(case_fx, &format!("cell_dm{kf}"));
            lnt[k] = o.input(case_fx, &format!("lnT{kf}"));
            for j in 0..NCD {
                x_fx[k * MD + j] =
                    o.input(case_fx, &format!("X_{kf}_{}", j + 1));
            }
        }
        let mut sum_mass = vec![0.0_f64; NZD];
        let mut mass = vec![0.0_f64; NCD * NZD];
        let mut dx_dm = vec![0.0_f64; NCD * NZD];
        let mut x_direct = x_fx.clone();
        let mut dx_dm_direct = vec![0.0_f64; NCD * NZD];
        let mut mass_direct = vec![0.0_f64; NCD * NZD];
        for k in 0..NZD {
            for j in 0..NCD {
                mass_direct[k * NCD + j] = cell_dm[k] * x_fx[k * MD + j];
            }
        }
        let mut sum_direct = vec![0.0_f64; NZD];
        fix_negative_masses(NCD, 0, NZD - 1, &cell_dm, &mut mass_direct)
            .expect("fix_negative_masses");
        fix_species_conservation(
            NCD,
            0,
            NZD - 1,
            mtotal,
            &xtotal_init,
            1.0e-9,
            1.0e-6,
            &mut mass_direct,
            &mut sum_direct,
        )
        .expect("fix_species_conservation");
        fix_single_point_extremes(
            NCD,
            0,
            NZD - 1,
            LN10 * 99.0,
            &lnt,
            &mut sum_direct,
            &mut mass_direct,
        )
        .expect("fix_single_point_extremes");
        for k in 0..NZD {
            get1_dx_dm(
                k,
                NCD,
                0,
                NZD - 1,
                &mass_direct,
                &sum_direct,
                &mut dx_dm_direct,
            )
            .expect("get1_dx_dm");
        }
        redistribute_mass(
            NCD,
            MD,
            0,
            NZD - 1,
            NZD,
            &mut sum_direct,
            &mass_direct,
            &dx_dm_direct,
            &xtotal_init,
            &cell_dm,
            &mut x_direct,
        )
        .expect("redistribute_mass");
        fixup(
            NZD,
            NCD,
            MD,
            0,
            NZD - 1,
            -1.0e-4,
            1.0e-9,
            1.0e-6,
            &cell_dm,
            mtotal,
            &xtotal_init,
            &mut x_fx,
            &lnt,
            &mut sum_mass,
            &mut mass,
            &mut dx_dm,
        )
        .expect("fixup");
        for k in 0..NZD {
            assert_eq!(sum_direct[k].to_bits(), sum_mass[k].to_bits());
            let kf = k + 1;
            o.expect(case_fx, &format!("sum_mass{kf}"), sum_mass[k]);
            for j in 0..NCD {
                assert_eq!(
                    mass_direct[k * NCD + j].to_bits(),
                    mass[k * NCD + j].to_bits()
                );
                assert_eq!(
                    dx_dm_direct[k * NCD + j].to_bits(),
                    dx_dm[k * NCD + j].to_bits()
                );
                assert_eq!(
                    x_direct[k * MD + j].to_bits(),
                    x_fx[k * MD + j].to_bits()
                );
                let jf = j + 1;
                o.expect(case_fx, &format!("X_{kf}_{jf}"), x_fx[k * MD + j]);
                o.expect(
                    case_fx,
                    &format!("mass_{kf}_{jf}"),
                    mass[k * NCD + j],
                );
                o.expect(
                    case_fx,
                    &format!("dX_dm_{kf}_{jf}"),
                    dx_dm[k * NCD + j],
                );
            }
        }
    }
}
mod batch4 {
    use spyres_chem::NuclideCatalog;
    use spyres_const::{
        MixingType, L_SUN, M_SUN, R_SUN, SECYER, STANDARD_CGRAV,
    };
    use spyres_star::evolve::termination::{
        do_check_limits, LimitCheckOutcome,
    };
    use spyres_star::inlist::runner::DefaultStarExtras;
    use spyres_star::rotation::unwired::compute_j_fluxes_and_extra_jdot;
    use spyres_star::winds::winds::{
        eval_dutch_wind, eval_vink_wind, DutchLowTScheme,
    };
    use spyres_star::{
        do_set_mdot, eval_rlo_wind, eval_super_eddington_wind,
        set_rotation_mixing_info, update_rotation_mixing_info, StarControls,
        StarJobControls, StarModel,
    };

    use super::oracle::Oracle;

    const NZ: usize = 8;

    fn basic_net_ids() -> [usize; 8] {
        let cat = NuclideCatalog::builtin_ref();
        ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"].map(|name| {
            cat.get_nuclide_index(name)
                .unwrap_or_else(|| panic!("missing nuclide {name}"))
        })
    }

    pub(crate) fn run_rotmix(o: &Oracle) {
        for case in o.cases_with_prefix("rm_rotmix_") {
            let d_om = o.input_bool(&case, "d_omega_flag");
            let first_run = o.input_bool(&case, "doing_first");
            let prev_st = o.input_bool(&case, "prev_st");
            let skip_cz = o.input_bool(&case, "skip_cz");

            let mut job = StarJobControls::default();
            job.use_d_omega_for_am_nu_rot = d_om;

            let mut ctrl = StarControls::default();
            ctrl.rotation_flag = true;
            ctrl.d_omega_flag = d_om;
            ctrl.am_nu_rot_flag = false;
            ctrl.mix_wind.skip_rotation_in_convection_zones = skip_cz;
            ctrl.mix_wind.d_dsi_factor = 1.0;
            ctrl.mix_wind.d_sh_factor = 1.0;
            ctrl.mix_wind.d_ssi_factor = 1.0;
            ctrl.mix_wind.d_es_factor = 1.0;
            ctrl.mix_wind.d_gsf_factor = 1.0;
            ctrl.mix_wind.d_st_factor = 1.0;
            ctrl.mix_wind.d_visc_factor = 1.0;
            ctrl.mix_wind.am_d_mix_factor = 0.5;
            ctrl.mix_wind.am_nu_factor = 1.0;
            ctrl.mix_wind.am_nu_non_rotation_factor = 1.0;
            ctrl.mix_wind.am_nu_dsi_factor = 1.0;
            ctrl.mix_wind.am_nu_sh_factor = 1.0;
            ctrl.mix_wind.am_nu_ssi_factor = 1.0;
            ctrl.mix_wind.am_nu_es_factor = 1.0;
            ctrl.mix_wind.am_nu_gsf_factor = 1.0;
            ctrl.mix_wind.am_nu_st_factor = 1.0;
            ctrl.mix_wind.am_nu_visc_factor = 1.0;
            ctrl.mix_wind.am_nu_omega_rot_factor = 1.0;
            ctrl.mix_wind.am_nu_omega_non_rot_factor = 1.0;
            ctrl.mix_wind.am_nu_j_rot_factor = 1.0;
            ctrl.mix_wind.am_nu_j_non_rot_factor = 1.0;
            ctrl.mix_wind.smooth_d_dsi = i64::from(d_om);
            ctrl.mix_wind.smooth_d_sh = i64::from(d_om);
            ctrl.mix_wind.smooth_d_ssi = 0;
            ctrl.mix_wind.smooth_d_es = 0;
            ctrl.mix_wind.smooth_d_gsf = 0;
            ctrl.mix_wind.smooth_d_st = i64::from(d_om);
            ctrl.mix_wind.smooth_nu_st = i64::from(d_om);
            ctrl.mix_wind.smooth_d_omega = i64::from(d_om);
            ctrl.mix_wind.smooth_am_nu_rot = 0;
            ctrl.mix_wind.d_mix_rotation_max_logt_full_on = 10.0;
            ctrl.mix_wind.d_mix_rotation_min_logt_full_off = 12.0;
            ctrl.mix_wind.d_mix_rotation_min_tau_full_off = 0.2;
            ctrl.mix_wind.d_mix_rotation_min_tau_full_on = 2.0;

            let mut m = StarModel::new(NZ, vec![2, 7], job, ctrl);
            m.xmstar = o.input(&case, "xmstar");
            m.mstar = m.xmstar;
            m.mstar_old = m.xmstar;
            m.dt = o.input(&case, "dt");
            m.aux.doing_relax = false;
            m.doing_first_model_of_run = first_run;
            m.aux.st_start.prev_mesh_have_st_start_info = prev_st;
            m.aux.st_start.prev_mesh_nz = NZ;
            m.aux.st_start.prev_mesh_dq = vec![0.0; NZ];
            m.aux.st_start.prev_mesh_d_st_start = vec![1.0e6; NZ];
            m.aux.st_start.prev_mesh_nu_st_start = vec![1.0e6; NZ];
            m.aux.mixing.grada_face = vec![0.0; NZ];
            m.aux.mixing.d_mix_non_rotation = vec![0.0; NZ];
            m.aux.smoothed_brunt_b = vec![0.0; NZ];
            m.aux.rotmix.grad_density = vec![0.55; NZ];
            m.aux.rotmix.grad_temperature = vec![0.25; NZ];

            for k in 0..NZ {
                let kf = k + 1;
                m.dq[k] = o.input(&case, &format!("dq{kf}"));
                m.aux.st_start.prev_mesh_dq[k] = m.dq[k];
                m.dm[k] = o.input(&case, &format!("dm{kf}"));
                m.q[k] = o.input(&case, &format!("q{kf}"));
                m.m[k] = o.input(&case, &format!("m{kf}"));
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.rmid[k] = o.input(&case, &format!("rmid{kf}"));
                m.grav[k] = o.input(&case, &format!("grav{kf}"));
                m.cgrav[k] = STANDARD_CGRAV;
                m.lum[k] = o.input(&case, &format!("L{kf}"));
                m.omega[k] = o.input(&case, &format!("omega{kf}"));
                m.j_rot[k] = o.input(&case, &format!("j_rot{kf}"));
                m.gradt[k] = o.input(&case, &format!("gradT{kf}"));
                m.aux.mixing.grada_face[k] =
                    o.input(&case, &format!("grada_face{kf}"));
                m.eps_nuc[k] = o.input(&case, &format!("eps_nuc{kf}"));
                m.eps_nuc_neu_total[k] = 1.0e1;
                m.non_nuc_neu[k] = 1.0;
                m.csound[k] = o.input(&case, &format!("csound{kf}"));
                m.rho[k] = o.input(&case, &format!("rho{kf}"));
                m.t[k] = o.input(&case, &format!("T{kf}"));
                m.ln_t[k] = spyres_math::log(m.t[k]);
                m.peos[k] = o.input(&case, &format!("Peos{kf}"));
                m.cp[k] = 2.5e8;
                m.cv[k] = 1.5e8;
                m.chi_rho[k] = 1.0;
                m.chi_t[k] = 1.0;
                m.abar[k] = o.input(&case, &format!("abar{kf}"));
                m.zbar[k] = o.input(&case, &format!("zbar{kf}"));
                m.opacity[k] = 0.35;
                m.gamma1[k] = 5.0 / 3.0;
                m.ye[k] = 0.5;
                m.tau[k] = o.input(&case, &format!("tau{kf}"));
                m.aux.smoothed_brunt_b[k] =
                    o.input(&case, &format!("brunt_B{kf}"));
                let mt_code = o.input_int(&case, &format!("mt{kf}")) as i32;
                m.mixing_type[k] =
                    MixingType::from_code(mt_code).expect("mixing_type");
                let d_nr = o.input(&case, &format!("d_nr{kf}"));
                m.aux.mixing.d_mix_non_rotation[k] = d_nr;
                m.d_mix[k] = d_nr;
            }

            let mut m_rot_info = m.clone();
            let d_mix_rot = update_rotation_mixing_info(&mut m)
                .expect("update_rotation_mixing_info");
            set_rotation_mixing_info(&mut m_rot_info)
                .expect("set_rotation_mixing_info");
            for k in 0..NZ {
                assert_eq!(
                    m_rot_info.aux.rotmix.d_dsi[k].to_bits(),
                    m.aux.rotmix.d_dsi[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.d_sh[k].to_bits(),
                    m.aux.rotmix.d_sh[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.d_ssi[k].to_bits(),
                    m.aux.rotmix.d_ssi[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.d_es[k].to_bits(),
                    m.aux.rotmix.d_es[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.d_gsf[k].to_bits(),
                    m.aux.rotmix.d_gsf[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.d_st[k].to_bits(),
                    m.aux.rotmix.d_st[k].to_bits()
                );
                assert_eq!(
                    m_rot_info.aux.rotmix.nu_st[k].to_bits(),
                    m.aux.rotmix.nu_st[k].to_bits()
                );
            }

            for k in 0..NZ {
                let kf = k + 1;
                o.expect(&case, &format!("D_visc{kf}"), m.aux.rotmix.d_visc[k]);
                o.expect(&case, &format!("D_DSI{kf}"), m.aux.rotmix.d_dsi[k]);
                o.expect(&case, &format!("D_SH{kf}"), m.aux.rotmix.d_sh[k]);
                o.expect(&case, &format!("D_SSI{kf}"), m.aux.rotmix.d_ssi[k]);
                o.expect(&case, &format!("D_ES{kf}"), m.aux.rotmix.d_es[k]);
                o.expect(&case, &format!("D_GSF{kf}"), m.aux.rotmix.d_gsf[k]);
                o.expect(&case, &format!("D_ST{kf}"), m.aux.rotmix.d_st[k]);
                o.expect(&case, &format!("nu_ST{kf}"), m.aux.rotmix.nu_st[k]);
                o.expect(
                    &case,
                    &format!("B_r{kf}"),
                    m.aux.rotmix.dynamo_b_r[k],
                );
                o.expect(
                    &case,
                    &format!("B_phi{kf}"),
                    m.aux.rotmix.dynamo_b_phi[k],
                );
                o.expect(
                    &case,
                    &format!("omega_shear{kf}"),
                    m.aux.rotmix.omega_shear[k],
                );
                o.expect(
                    &case,
                    &format!("Ri{kf}"),
                    m.aux.rotmix.richardson_number[k],
                );
                o.expect(
                    &case,
                    &format!("domega_dlnR{kf}"),
                    m.aux.rotmix.domega_dlnr[k],
                );
                o.expect(
                    &case,
                    &format!("D_omega{kf}"),
                    m.aux.rotmix.d_omega[k],
                );
                o.expect(&case, &format!("D_mix_rot{kf}"), d_mix_rot[k]);
                o.expect(&case, &format!("D_mix{kf}"), m.d_mix[k]);
                o.expect(&case, &format!("am_nu_rot{kf}"), m.aux.am_nu_rot[k]);
                o.expect(
                    &case,
                    &format!("am_nu_non_rot{kf}"),
                    m.aux.am_nu_non_rot[k],
                );
                o.expect(
                    &case,
                    &format!("am_nu_omega{kf}"),
                    m.aux.am_nu_omega[k],
                );
                o.expect(&case, &format!("am_nu_j{kf}"), m.aux.am_nu_j[k]);
            }
        }
    }

    pub(crate) fn run_jflux(o: &Oracle) {
        use spyres_star::rotation::unwired::{I_JROT_00, I_JROT_P1};
        for case in o.cases_with_prefix("jf_flux_") {
            let mut ctrl = StarControls::default();
            ctrl.mix_wind.am_d_mix_factor = o.input(&case, "am_D_mix_factor");
            let mut m =
                StarModel::new(NZ, vec![1], StarJobControls::default(), ctrl);
            m.r_center = 0.0;
            m.aux.i_rot = vec![0.0; NZ];
            m.aux.d_i_rot_dlnr = vec![0.0; NZ];
            m.aux.am_nu_omega = vec![0.0; NZ];
            for k in 0..NZ {
                let kf = k + 1;
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.rho[k] = o.input(&case, &format!("rho{kf}"));
                m.dm[k] = o.input(&case, &format!("dm{kf}"));
                m.aux.i_rot[k] = o.input(&case, &format!("i_rot{kf}"));
                m.aux.d_i_rot_dlnr[k] = o.input(&case, &format!("di_dlnr{kf}"));
                m.j_rot[k] = o.input(&case, &format!("j_rot{kf}"));
                m.aux.am_nu_omega[k] =
                    o.input(&case, &format!("am_nu_omega{kf}"));
            }
            let mut extras = DefaultStarExtras;
            let jf = compute_j_fluxes_and_extra_jdot(&mut m, &mut extras)
                .expect("compute_j_fluxes_and_extra_jdot");
            for k in 0..NZ {
                let kf = k + 1;
                o.expect(
                    &case,
                    &format!("am_nu_omega{kf}"),
                    m.aux.am_nu_omega[k],
                );
                o.expect(
                    &case,
                    &format!("extra_jdot{kf}"),
                    m.aux.extra_jdot[k],
                );
                o.expect(&case, &format!("jf_val{kf}"), jf[k].val);
                if o.has(&case, "out", &format!("jf_d_jr00{kf}")) {
                    o.expect(
                        &case,
                        &format!("jf_d_jr00{kf}"),
                        jf[k].d1[I_JROT_00],
                    );
                }
                o.expect(&case, &format!("jf_d_jrp1{kf}"), jf[k].d1[I_JROT_P1]);
            }
        }
    }

    pub(crate) fn run_winds_set_mdot(o: &Oracle) {
        let ids = basic_net_ids();
        for case in o.cases_with_prefix("wn_mdot_") {
            let is_hot = o.input_bool(&case, "is_hot");
            let lp = o.input(&case, "L_phot");
            let mp = o.input(&case, "M_phot");
            let tp = o.input(&case, "T_phot");
            let rp = o.input(&case, "R_phot");

            let mut ctrl = StarControls::default();
            if is_hot {
                ctrl.cool_wind_rgb_scheme = String::from("Dutch");
                ctrl.cool_wind_agb_scheme = String::from("Dutch");
                ctrl.mix_wind.hot_wind_scheme = String::from("Dutch");
                ctrl.mix_wind.dutch_wind_lowt_scheme = String::from("de Jager");
                ctrl.dutch_scaling_factor = 0.8;
            } else {
                ctrl.cool_wind_rgb_scheme = String::from("Reimers");
                ctrl.cool_wind_agb_scheme = String::from("Reimers");
                ctrl.mix_wind.hot_wind_scheme = String::from("Dutch");
                ctrl.reimers_scaling_factor = 0.5;
                ctrl.dutch_scaling_factor = 0.8;
            }

            let mut m = StarModel::new(
                NZ,
                ids.to_vec(),
                StarJobControls::default(),
                ctrl,
            );
            m.mstar = mp;
            m.xmstar = mp;
            m.cgrav.fill(STANDARD_CGRAV);
            m.aux.step_hist.prev_ledd = Some(1.0e9 * spyres_const::L_SUN);
            for k in 0..NZ {
                m.dm[k] = mp / NZ as f64;
                m.dq[k] = 1.0 / NZ as f64;
                m.q[k] = 1.0 - (k as f64) * m.dq[k];
                m.m[k] = mp * m.q[k];
                m.xa[k * 8] = 0.70;
                m.xa[k * 8 + 2] = 0.28;
                m.xa[k * 8 + 3] = 0.02;
                m.tau[k] = f64::midpoint(k as f64, 1.0);
            }
            m.lum[0] = lp;
            m.r[0] = rp;
            m.m[0] = mp;
            m.m_grav[0] = mp;
            m.teff = tp;
            m.aux.step_hist.l_phot = lp / spyres_const::L_SUN;
            m.photosphere = Some(spyres_star::io::report::PhotosphereInfo {
                r_cm: rp,
                l_erg: lp,
                r_rsun: rp / spyres_const::R_SUN,
                m_msun: mp / M_SUN,
                v_cm_s: 0.0,
                l_lsun: lp / spyres_const::L_SUN,
                t_phot: tp,
                black_body_t: tp,
                csound: 0.0,
                opacity: 0.0,
                logg: 0.0,
                column_density: None,
                cell_k_1based: 1,
            });

            // The driver leaves `s% starting_T_center` as `reset_star` left
            // it; any value below `max_T_center_for_full_mass_loss` (1d9 K)
            // gives the same wind (`star/private/winds.f90:255-268`).
            m.aux.step_hist.starting_t_center = Some(m.t[NZ - 1]);
            let mdot = do_set_mdot(&mut m).expect("do_set_mdot");
            o.expect(&case, "mstar_dot", mdot);

            let sedd = eval_super_eddington_wind(&m, lp, mp, rp, 1.0e9 * L_SUN);
            assert_eq!(sedd.to_bits(), 0.0_f64.to_bits());
            let mut xfer = 1.0;
            let rlo = eval_rlo_wind(&m, lp / L_SUN, rp / R_SUN, tp, &mut xfer);
            assert_eq!(rlo.to_bits(), 0.0_f64.to_bits());
            if is_hot {
                let z_surf = 1.0 - (0.70_f64 + 0.28_f64);
                let vink_w = eval_vink_wind(lp, mp, tp, z_surf, 0.8);
                let dutch_w = eval_dutch_wind(
                    lp,
                    mp,
                    rp,
                    tp,
                    0.70,
                    0.28,
                    z_surf,
                    DutchLowTScheme::DeJager,
                    0.8,
                );
                assert_eq!(dutch_w.to_bits(), vink_w.to_bits());
                assert_eq!(
                    (-(dutch_w * M_SUN / SECYER)).to_bits(),
                    mdot.to_bits()
                );
            }
        }
    }

    pub(crate) fn run_check_limits(o: &Oracle) {
        let ids = basic_net_ids();
        for case in o.cases_with_prefix("cl_lim_") {
            let icase = o.input_int(&case, "icase");
            let mut ctrl = StarControls::default();
            ctrl.rsp_flag = false;
            ctrl.u_flag = false;
            ctrl.v_flag = false;
            ctrl.rotation_flag = false;
            if icase == 2 {
                ctrl.max_age = 5.0e6;
            } else if icase == 3 || icase == 4 {
                ctrl.xa_central_lower_limit_species = vec![String::from("h1")];
                ctrl.xa_central_lower_limit = vec![0.10];
                ctrl.ts_stop.when_to_stop_rtol = 1.0e-3;
                ctrl.ts_stop.when_to_stop_atol = 1.0e-4;
            } else if icase == 5 {
                ctrl.star_species_mass_min_limit_iso = String::from("h1");
                ctrl.star_species_mass_min_limit = 1.5;
            }

            let mut m = StarModel::new(
                NZ,
                ids.to_vec(),
                StarJobControls::default(),
                ctrl,
            );
            m.xmstar = o.input(&case, "xmstar");
            m.mstar = m.xmstar;
            m.m_center = 0.0;
            m.r_center = 0.0;
            m.model_number = 10;
            m.time_sec = o.input(&case, "time");
            m.star_age = m.time_sec / spyres_const::SECYER;
            m.dt = o.input(&case, "dt");
            m.aux.eps_nuc_categories.resize(NZ, [0.0; 24]);

            for k in 0..NZ {
                let kf = k + 1;
                m.dq[k] = o.input(&case, &format!("dq{kf}"));
                m.dm[k] = o.input(&case, &format!("dm{kf}"));
                m.dm_bar[k] = m.dm[k];
                m.q[k] = o.input(&case, &format!("q{kf}"));
                m.m[k] = o.input(&case, &format!("m{kf}"));
                m.m_grav[k] = m.m[k];
                m.cgrav[k] = STANDARD_CGRAV;
                m.r[k] = o.input(&case, &format!("r{kf}"));
                m.lum[k] = o.input(&case, &format!("L{kf}"));
                m.t[k] = o.input(&case, &format!("T{kf}"));
                m.ln_t[k] = spyres_math::log(m.t[k]);
                m.rho[k] = o.input(&case, &format!("rho{kf}"));
                m.peos[k] = o.input(&case, &format!("Peos{kf}"));
                m.ln_peos[k] = spyres_math::log(m.peos[k]);
                m.gam[k] = 1.0e-2;
                m.gamma1[k] = 5.0 / 3.0;
                m.csound[k] = 1.0e6;
                m.grav[k] = m.cgrav[k] * m.m[k] / (m.r[k] * m.r[k]);
                m.opacity[k] = 0.4;
                m.tau[k] = o.input(&case, &format!("tau{kf}"));
                m.eta[k] = -5.0;
                m.abar[k] = 1.3;
                m.zbar[k] = 1.0;
                m.mu[k] = 0.6;
                m.ye[k] = 0.85;
                m.cp[k] = 2.5e8;
                m.cv[k] = 1.5e8;
                m.energy[k] = 1.0e13;
                m.eps_nuc[k] = 0.0;
                let xh1 = o.input(&case, &format!("xh1_{kf}"));
                let xhe4 = o.input(&case, &format!("xhe4_{kf}"));
                let xc12 = o.input(&case, &format!("xc12_{kf}"));
                m.xa[k * 8] = xh1;
                m.xa[k * 8 + 2] = xhe4;
                m.xa[k * 8 + 3] = xc12;
                m.xh_mass[k] = xh1;
                m.yhe_mass[k] = xhe4;
            }
            let _ = 2.0 * M_SUN;
            spyres_star::do_report_summaries(&mut m)
                .expect("do_report_summaries");

            let outcome =
                do_check_limits(&mut m, None, false).expect("do_check_limits");
            let code = match outcome {
                LimitCheckOutcome::KeepGoing => 0_i64,
                LimitCheckOutcome::Redo { .. } => 1_i64,
                LimitCheckOutcome::Retry { .. } => 2_i64,
                LimitCheckOutcome::Terminate { .. } => 3_i64,
            };
            o.expect_int(&case, "res", code);
            o.expect_int(
                &case,
                "phase",
                i64::from(m.aux.step_hist.phase_of_evolution),
            );
        }
    }
}
mod timestep {
    use spyres_chem::NUM_CATEGORIES;
    use spyres_const::MixingType;
    use spyres_star::evolve::timestep::{eval_varcontrol, filter_limit};
    use spyres_star::io::report::PhotosphereInfo;
    use spyres_star::state::aux_hooks::ResultReason;
    use spyres_star::{
        timestep_controller, StarControls, StarJobControls, StarModel,
        TimestepAction,
    };

    use super::oracle::Oracle;

    const NSP: usize = 8;

    /// Runs every `ts_*` case.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub(crate) fn run(o: &Oracle) {
        for case in o.cases_with_prefix("ts_") {
            let mut m = build_ts_model(o, &case);
            let vc_direct = eval_varcontrol(&m).expect("eval_varcontrol");
            let vc_target = spyres_autodiff::f_max_mesa(
                m.controls.varcontrol_target,
                1.0e-99,
            );
            let (act, rep) = timestep_controller(&mut m);
            if case == "ts_vc_first_order" {
                assert_eq!(
                    (vc_direct / vc_target).to_bits(),
                    m.dt_limit_ratio.to_bits()
                );
            } else if case == "ts_vc_h211" {
                let lim1 = filter_limit(1.0 / m.dt_limit_ratio);
                let lim_prev = filter_limit(1.0 / m.dt_limit_ratio_old);
                let dt_next_direct = m.dt
                    * filter_limit(
                        spyres_math::pow(lim1, 0.25)
                            * spyres_math::pow(lim_prev, 0.25)
                            * spyres_math::pow(m.dt / m.dt_old, -0.25),
                    );
                let max_dt = m.controls.ts_stop.max_timestep_factor * m.dt;
                let dt_next_clamped =
                    spyres_autodiff::f_min_mesa(dt_next_direct, max_dt);
                assert!(dt_next_direct > max_dt);
                assert_eq!(dt_next_clamped.to_bits(), m.dt_next.to_bits());
            }
            let act_code = match act {
                TimestepAction::KeepGoing => 0,
                TimestepAction::Retry(_) => 2,
                TimestepAction::Terminate(_)
                | TimestepAction::TerminateBlank => 3,
            };
            let rr_code = match m.aux.step_hist.result_reason {
                ResultReason::TimestepLimits => 13,
                _ => 0,
            };
            o.expect_int(&case, "action", act_code);
            o.expect_int(&case, "why_Tlim", rep.why_tlim as i64);
            o.expect_int(&case, "result_reason", rr_code);
            o.expect(&case, "dt_next", m.dt_next);
            o.expect(&case, "dt_limit_ratio", m.dt_limit_ratio);
            let why_cnt = if rep.why_tlim > 0 {
                m.aux
                    .step_hist
                    .dt_why_count
                    .get(rep.why_tlim - 1)
                    .copied()
                    .unwrap_or(0) as i64
            } else {
                0
            };
            let retry_cnt = if rep.why_tlim > 0 {
                m.aux
                    .step_hist
                    .dt_why_retry_count
                    .get(rep.why_tlim - 1)
                    .copied()
                    .unwrap_or(0) as i64
            } else {
                0
            };
            o.expect_int(&case, "dt_why_count", why_cnt);
            o.expect_int(&case, "dt_why_retry_count", retry_cnt);
        }
    }

    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    fn build_ts_model(o: &Oracle, case: &str) -> StarModel {
        let nz = o.input_int(case, "nz") as usize;
        let mut chem_id = Vec::with_capacity(NSP);
        for j in 1..=NSP {
            chem_id.push(o.input_int(case, &format!("chem_id{j}")) as usize);
        }

        let mut ctrl = StarControls {
            rotation_flag: o.input_bool(case, "rotation_flag"),
            v_flag: o.input_bool(case, "v_flag"),
            u_flag: o.input_bool(case, "u_flag"),
            op_split_burn: o.input_bool(case, "op_split_burn"),
            do_element_diffusion: o.input_bool(case, "do_element_diffusion"),
            varcontrol_target: o.input(case, "varcontrol_target"),
            max_years_for_timestep: o.input(case, "max_years_for_timestep"),
            op_split_burn_min_t: o.input(case, "op_split_burn_min_T"),
            lnuc_div_l_zams_limit: o.input(case, "Lnuc_div_L_zams_limit"),
            ..StarControls::default()
        };

        ctrl.mix_wind.do_adjust_j_lost = o.input_bool(case, "do_adjust_J_lost");
        ctrl.mix_wind.delta_mdot_atol = o.input(case, "delta_mdot_atol");
        ctrl.mix_wind.delta_mdot_rtol = o.input(case, "delta_mdot_rtol");
        ctrl.mix_wind.delta_mdot_limit = o.input(case, "delta_mdot_limit");
        ctrl.mix_wind.delta_mdot_hard_limit =
            o.input(case, "delta_mdot_hard_limit");

        let ts = &mut ctrl.ts_stop;
        ts.use_dt_low_pass_controller =
            o.input_bool(case, "use_dt_low_pass_controller");
        ts.never_skip_hard_limits =
            o.input_bool(case, "never_skip_hard_limits");
        ts.relax_hard_limits_after_retry =
            o.input_bool(case, "relax_hard_limits_after_retry");
        ts.gold_solver_iters_timestep_limit =
            o.input_int(case, "gold_solver_iters_timestep_limit") as isize;
        ts.burn_steps_limit = o.input_int(case, "burn_steps_limit") as isize;
        ctrl.burn_steps_hard_limit =
            o.input_int(case, "burn_steps_hard_limit") as usize;
        let ts = &mut ctrl.ts_stop;
        ts.diffusion_steps_limit =
            o.input_int(case, "diffusion_steps_limit") as isize;
        ts.diffusion_steps_hard_limit =
            o.input_int(case, "diffusion_steps_hard_limit") as isize;
        ts.diffusion_iters_limit =
            o.input_int(case, "diffusion_iters_limit") as isize;
        ts.diffusion_iters_hard_limit =
            o.input_int(case, "diffusion_iters_hard_limit") as isize;

        ts.min_allowed_varcontrol_target =
            o.input(case, "min_allowed_varcontrol_target");
        ts.varcontrol_dt_limit_ratio_hard_max =
            o.input(case, "varcontrol_dt_limit_ratio_hard_max");
        ts.force_timestep = o.input(case, "force_timestep");
        ts.max_timestep = o.input(case, "max_timestep");
        ts.max_timestep_factor = o.input(case, "max_timestep_factor");
        ts.min_timestep_factor = o.input(case, "min_timestep_factor");
        ts.min_logt_for_max_timestep_factor_at_high_t =
            o.input(case, "min_logT_for_max_timestep_factor_at_high_T");
        ts.max_timestep_factor_at_high_t =
            o.input(case, "max_timestep_factor_at_high_T");

        ts.adjust_j_q_limit = o.input(case, "adjust_J_q_limit");
        ts.adjust_j_q_hard_limit = o.input(case, "adjust_J_q_hard_limit");
        ts.dl_div_l_limit_min_l = o.input(case, "dL_div_L_limit_min_L");
        ts.dl_div_l_limit = o.input(case, "dL_div_L_limit");
        ts.dl_div_l_hard_limit = o.input(case, "dL_div_L_hard_limit");
        ts.delta_lgp_limit = o.input(case, "delta_lgP_limit");
        ts.delta_lgp_hard_limit = o.input(case, "delta_lgP_hard_limit");
        ts.delta_lgrho_limit = o.input(case, "delta_lgRho_limit");
        ts.delta_lgrho_hard_limit = o.input(case, "delta_lgRho_hard_limit");
        ts.delta_lgt_limit = o.input(case, "delta_lgT_limit");
        ts.delta_lgt_hard_limit = o.input(case, "delta_lgT_hard_limit");
        ts.delta_lge_limit = o.input(case, "delta_lgE_limit");
        ts.delta_lge_hard_limit = o.input(case, "delta_lgE_hard_limit");
        ts.delta_lgr_limit = o.input(case, "delta_lgR_limit");
        ts.delta_lgr_hard_limit = o.input(case, "delta_lgR_hard_limit");
        ts.delta_lgl_nuc_cat_limit = o.input(case, "delta_lgL_nuc_cat_limit");
        ts.delta_lgl_nuc_cat_hard_limit =
            o.input(case, "delta_lgL_nuc_cat_hard_limit");
        ts.lgl_nuc_cat_burn_min = o.input(case, "lgL_nuc_cat_burn_min");
        ts.delta_lgl_h_limit = o.input(case, "delta_lgL_H_limit");
        ts.delta_lgl_h_hard_limit = o.input(case, "delta_lgL_H_hard_limit");
        ts.lgl_h_burn_min = o.input(case, "lgL_H_burn_min");
        ts.lgl_h_drop_factor = o.input(case, "lgL_H_drop_factor");
        ts.delta_lgl_he_limit = o.input(case, "delta_lgL_He_limit");
        ts.delta_lgl_he_hard_limit = o.input(case, "delta_lgL_He_hard_limit");
        ts.lgl_he_burn_min = o.input(case, "lgL_He_burn_min");
        ts.delta_lgl_z_limit = o.input(case, "delta_lgL_z_limit");
        ts.delta_lgl_z_hard_limit = o.input(case, "delta_lgL_z_hard_limit");
        ts.lgl_z_burn_min = o.input(case, "lgL_z_burn_min");
        ts.min_lgt_for_lgl_power_photo_limit =
            o.input(case, "min_lgT_for_lgL_power_photo_limit");
        ts.delta_lgl_power_photo_limit =
            o.input(case, "delta_lgL_power_photo_limit");
        ts.delta_lgl_power_photo_hard_limit =
            o.input(case, "delta_lgL_power_photo_hard_limit");
        ts.lgl_power_photo_burn_min = o.input(case, "lgL_power_photo_burn_min");
        ts.max_lgt_for_lgl_nuc_limit =
            o.input(case, "max_lgT_for_lgL_nuc_limit");
        ts.delta_lgl_nuc_limit = o.input(case, "delta_lgL_nuc_limit");
        ts.delta_lgl_nuc_hard_limit = o.input(case, "delta_lgL_nuc_hard_limit");
        ts.lgl_nuc_burn_min = o.input(case, "lgL_nuc_burn_min");
        ts.delta_lgteff_limit = o.input(case, "delta_lgTeff_limit");
        ts.delta_lgteff_hard_limit = o.input(case, "delta_lgTeff_hard_limit");
        ts.delta_lgrho_cntr_limit = o.input(case, "delta_lgRho_cntr_limit");
        ts.delta_lgrho_cntr_hard_limit =
            o.input(case, "delta_lgRho_cntr_hard_limit");
        ts.delta_lgt_cntr_limit = o.input(case, "delta_lgT_cntr_limit");
        ts.delta_lgt_cntr_hard_limit =
            o.input(case, "delta_lgT_cntr_hard_limit");
        ts.delta_lgt_cntr_limit_only_after_near_zams =
            o.input_bool(case, "delta_lgT_cntr_limit_only_after_near_zams");
        ts.delta_lgp_cntr_limit = o.input(case, "delta_lgP_cntr_limit");
        ts.delta_lgp_cntr_hard_limit =
            o.input(case, "delta_lgP_cntr_hard_limit");
        ts.delta_lgt_max_limit_lgt_min =
            o.input(case, "delta_lgT_max_limit_lgT_min");
        ts.delta_lgt_max_limit_only_after_near_zams =
            o.input_bool(case, "delta_lgT_max_limit_only_after_near_zams");
        ts.delta_lgt_max_limit = o.input(case, "delta_lgT_max_limit");
        ts.delta_lgt_max_hard_limit = o.input(case, "delta_lgT_max_hard_limit");
        ts.delta_lgt_max_at_high_t_limit_lgt_min =
            o.input(case, "delta_lgT_max_at_high_T_limit_lgT_min");
        ts.delta_lgt_max_at_high_t_limit =
            o.input(case, "delta_lgT_max_at_high_T_limit");
        ts.delta_lgt_max_at_high_t_hard_limit =
            o.input(case, "delta_lgT_max_at_high_T_hard_limit");
        ts.mint_for_hight_ye_limit = o.input(case, "minT_for_highT_Ye_limit");
        ts.delta_ye_hight_limit = o.input(case, "delta_Ye_highT_limit");
        ts.delta_ye_hight_hard_limit =
            o.input(case, "delta_Ye_highT_hard_limit");
        ts.delta_log_eps_nuc_limit = o.input(case, "delta_log_eps_nuc_limit");
        ts.delta_log_eps_nuc_hard_limit =
            o.input(case, "delta_log_eps_nuc_hard_limit");
        ts.delta_dx_div_x_cntr_min = o.input(case, "delta_dX_div_X_cntr_min");
        ts.delta_dx_div_x_cntr_max = o.input(case, "delta_dX_div_X_cntr_max");
        ts.delta_dx_div_x_cntr_limit =
            o.input(case, "delta_dX_div_X_cntr_limit");
        ts.delta_dx_div_x_cntr_hard_limit =
            o.input(case, "delta_dX_div_X_cntr_hard_limit");
        ts.delta_dx_div_x_drop_only =
            o.input_bool(case, "delta_dX_div_X_drop_only");

        ts.delta_lg_xh_cntr_limit = o.input(case, "delta_lg_XH_cntr_limit");
        ts.delta_lg_xh_cntr_hard_limit =
            o.input(case, "delta_lg_XH_cntr_hard_limit");
        ts.delta_lg_xh_cntr_min = o.input(case, "delta_lg_XH_cntr_min");
        ts.delta_lg_xh_cntr_max = o.input(case, "delta_lg_XH_cntr_max");
        ts.delta_lg_xhe_cntr_limit = o.input(case, "delta_lg_XHe_cntr_limit");
        ts.delta_lg_xhe_cntr_hard_limit =
            o.input(case, "delta_lg_XHe_cntr_hard_limit");
        ts.delta_lg_xhe_cntr_min = o.input(case, "delta_lg_XHe_cntr_min");
        ts.delta_lg_xhe_cntr_max = o.input(case, "delta_lg_XHe_cntr_max");
        ts.delta_lg_xc_cntr_limit = o.input(case, "delta_lg_XC_cntr_limit");
        ts.delta_lg_xc_cntr_hard_limit =
            o.input(case, "delta_lg_XC_cntr_hard_limit");
        ts.delta_lg_xc_cntr_min = o.input(case, "delta_lg_XC_cntr_min");
        ts.delta_lg_xc_cntr_max = o.input(case, "delta_lg_XC_cntr_max");
        ts.delta_lg_xne_cntr_limit = o.input(case, "delta_lg_XNe_cntr_limit");
        ts.delta_lg_xne_cntr_hard_limit =
            o.input(case, "delta_lg_XNe_cntr_hard_limit");
        ts.delta_lg_xne_cntr_min = o.input(case, "delta_lg_XNe_cntr_min");
        ts.delta_lg_xne_cntr_max = o.input(case, "delta_lg_XNe_cntr_max");
        ts.delta_lg_xo_cntr_limit = o.input(case, "delta_lg_XO_cntr_limit");
        ts.delta_lg_xo_cntr_hard_limit =
            o.input(case, "delta_lg_XO_cntr_hard_limit");
        ts.delta_lg_xo_cntr_min = o.input(case, "delta_lg_XO_cntr_min");
        ts.delta_lg_xo_cntr_max = o.input(case, "delta_lg_XO_cntr_max");

        ts.delta_xh_cntr_limit = o.input(case, "delta_XH_cntr_limit");
        ts.delta_xh_cntr_hard_limit = o.input(case, "delta_XH_cntr_hard_limit");
        ts.delta_xhe_cntr_limit = o.input(case, "delta_XHe_cntr_limit");
        ts.delta_xhe_cntr_hard_limit =
            o.input(case, "delta_XHe_cntr_hard_limit");
        ts.delta_xc_cntr_limit = o.input(case, "delta_XC_cntr_limit");
        ts.delta_xc_cntr_hard_limit = o.input(case, "delta_XC_cntr_hard_limit");
        ts.delta_xne_cntr_limit = o.input(case, "delta_XNe_cntr_limit");
        ts.delta_xne_cntr_hard_limit =
            o.input(case, "delta_XNe_cntr_hard_limit");
        ts.delta_xo_cntr_limit = o.input(case, "delta_XO_cntr_limit");
        ts.delta_xo_cntr_hard_limit = o.input(case, "delta_XO_cntr_hard_limit");

        ts.delta_lg_star_mass_limit = o.input(case, "delta_lg_star_mass_limit");
        ts.delta_lg_star_mass_hard_limit =
            o.input(case, "delta_lg_star_mass_hard_limit");
        ts.delta_lgl_limit_l_min = o.input(case, "delta_lgL_limit_L_min");
        ts.delta_lgl_limit = o.input(case, "delta_lgL_limit");
        ts.delta_lgl_hard_limit = o.input(case, "delta_lgL_hard_limit");
        ts.dt_div_dt_cell_collapse_limit =
            o.input(case, "dt_div_dt_cell_collapse_limit");
        ts.dt_div_dt_cell_collapse_hard_limit =
            o.input(case, "dt_div_dt_cell_collapse_hard_limit");
        ts.dt_div_min_dr_div_cs_limit =
            o.input(case, "dt_div_min_dr_div_cs_limit");
        ts.dt_div_min_dr_div_cs_hard_limit =
            o.input(case, "dt_div_min_dr_div_cs_hard_limit");
        ts.delta_hr_limit = o.input(case, "delta_HR_limit");
        ts.delta_hr_hard_limit = o.input(case, "delta_HR_hard_limit");
        ts.delta_hr_ds_l = o.input(case, "delta_HR_ds_L");
        ts.delta_hr_ds_teff = o.input(case, "delta_HR_ds_Teff");
        ts.limit_for_rel_error_in_energy_conservation =
            o.input(case, "limit_for_rel_error_in_energy_conservation");
        ts.hard_limit_for_rel_error_in_energy_conservation =
            o.input(case, "hard_limit_for_rel_error_in_energy_conservation");
        ts.dx_nuc_drop_limit = o.input(case, "dX_nuc_drop_limit");
        ts.dx_nuc_drop_limit_at_high_t =
            o.input(case, "dX_nuc_drop_limit_at_high_T");
        ts.dx_nuc_drop_hard_limit = o.input(case, "dX_nuc_drop_hard_limit");
        ts.dx_nuc_drop_min_x_limit = o.input(case, "dX_nuc_drop_min_X_limit");
        ts.dx_nuc_drop_max_a_limit = o.input(case, "dX_nuc_drop_max_A_limit");
        ts.dx_nuc_drop_min_yrs_for_dt =
            o.input(case, "dX_nuc_drop_min_yrs_for_dt");

        ts.dx_limit_species[0] = match o.input_int(case, "dX_sp1_code") {
            1 => String::from("c12"),
            2 => String::from("o16"),
            3 => String::from("Z"),
            _ => String::from("h1"),
        };
        ts.dx_limit[0] = o.input(case, "dX_limit1");
        ts.dx_hard_limit[0] = o.input(case, "dX_hard_limit1");
        ts.dx_limit_min_x[0] = o.input(case, "dX_limit_min_X1");
        ts.dx_div_x_limit[0] = o.input(case, "dX_div_X_limit1");
        ts.dx_div_x_hard_limit[0] = o.input(case, "dX_div_X_hard_limit1");
        ts.dx_div_x_limit_min_x[0] = o.input(case, "dX_div_X_limit_min_X1");
        ts.dx_div_x_at_high_t_limit_lgt_min[0] =
            o.input(case, "dX_div_X_at_high_T_limit_lgT_min1");
        ts.dx_div_x_at_high_t_limit[0] =
            o.input(case, "dX_div_X_at_high_T_limit1");
        ts.dx_div_x_at_high_t_hard_limit[0] =
            o.input(case, "dX_div_X_at_high_T_hard_limit1");
        ts.dx_mix_dist_limit = o.input(case, "dX_mix_dist_limit");
        for (j, slot) in ts.dx_decreases_only.iter_mut().enumerate().take(NSP) {
            *slot = o.input_bool(case, &format!("dX_decreases_only{}", j + 1));
        }

        let mut m =
            StarModel::new(nz, chem_id, StarJobControls::default(), ctrl);
        m.using_gold_tolerances = o.input_bool(case, "using_gold_tolerances");
        m.doing_first_model_of_run =
            o.input_bool(case, "doing_first_model_of_run");
        m.aux.doing_relax = o.input_bool(case, "doing_relax");
        m.used_extra_iter_in_solver_for_accretion =
            o.input_bool(case, "used_extra_iter_in_solver_for_accretion");
        m.model_number = o.input_int(case, "model_number") as usize;
        m.aux.step_hist.timestep_hold = o.input_int(case, "timestep_hold");
        let retry_m = o.input_int(case, "model_number_for_last_retry");
        m.aux.step_hist.model_number_for_last_retry = retry_m;
        m.aux.step_hist.last_solver_iterations =
            o.input_int(case, "num_solver_iterations") as usize;
        m.aux.step_hist.num_diffusion_solver_steps =
            o.input_int(case, "num_diffusion_solver_steps") as usize;
        m.aux.step_hist.num_diffusion_solver_iters =
            o.input_int(case, "num_diffusion_solver_iters") as usize;

        m.dt = o.input(case, "dt");
        m.dt_old = o.input(case, "dt_old");
        m.dt_next = o.input(case, "dt_next");
        m.dt_limit_ratio_old = o.input(case, "dt_limit_ratio_old");
        m.mstar = o.input(case, "mstar");
        m.mstar_old = o.input(case, "mstar_old");
        m.xmstar = o.input(case, "xmstar");
        m.mstar_dot = o.input(case, "mstar_dot");
        m.aux.step_hist.mstar_dot_old = o.input(case, "mstar_dot_old");
        m.teff = o.input(case, "Teff");
        m.aux.step_hist.teff_old = o.input(case, "Teff_old");
        m.aux.step_hist.l_surf_old = o.input(case, "L_surf_old");
        let l_phot = o.input(case, "L_phot");
        m.aux.step_hist.l_phot = l_phot;
        m.aux.step_hist.l_phot_old = o.input(case, "L_phot_old");
        m.photosphere = Some(PhotosphereInfo {
            r_cm: 0.0,
            l_erg: 0.0,
            r_rsun: 0.0,
            m_msun: 0.0,
            v_cm_s: 0.0,
            l_lsun: l_phot,
            t_phot: 0.0,
            black_body_t: 0.0,
            csound: 0.0,
            opacity: 0.0,
            logg: 0.0,
            column_density: None,
            cell_k_1based: 0,
        });
        m.aux.step_hist.total_energy_end = o.input(case, "total_energy_end");
        m.aux.step_hist.error_in_energy_conservation =
            o.input(case, "error_in_energy_conservation");
        m.adjust_j_q = o.input(case, "adjust_J_q");
        m.aux.step_hist.power_h_burn_old = o.input(case, "power_h_burn_old");
        m.aux.step_hist.power_he_burn_old = o.input(case, "power_he_burn_old");
        m.aux.step_hist.power_z_burn_old = o.input(case, "power_z_burn_old");
        m.aux.step_hist.power_photo_old = o.input(case, "power_photo_old");
        m.aux.step_hist.power_nuc_burn_old =
            o.input(case, "power_nuc_burn_old");

        let n_mix = o.input_int(case, "num_mix_boundaries") as usize;
        m.aux.mixing.mix_bdy_q.clear();
        m.aux.mixing.mix_bdy_loc.clear();
        for j in 1..=n_mix {
            m.aux
                .mixing
                .mix_bdy_q
                .push(o.input(case, &format!("mix_bdy_q{j}")));
            m.aux.mixing.mix_bdy_loc.push(
                (o.input_int(case, &format!("mix_bdy_loc{j}")) - 1) as usize,
            );
        }
        let n_conv = o.input_int(case, "num_conv_boundaries") as usize;
        m.aux.mixing.conv_bdy_loc.clear();
        for j in 1..=n_conv {
            m.aux.mixing.conv_bdy_loc.push(
                (o.input_int(case, &format!("conv_bdy_loc{j}")) - 1) as usize,
            );
        }

        m.lnd_old = vec![0.0; nz];
        m.ln_t_old = vec![0.0; nz];
        m.ln_r_old = vec![0.0; nz];
        m.lnd_start = vec![0.0; nz];
        m.ln_t_start = vec![0.0; nz];
        m.aux.t_start = vec![0.0; nz];
        m.ln_r_start = vec![0.0; nz];
        m.ln_peos_start = vec![0.0; nz];
        m.energy_start = vec![0.0; nz];
        m.lum_start = vec![0.0; nz];
        m.ye_start = vec![0.0; nz];
        m.eps_nuc_start = vec![0.0; nz];
        m.lum_by_category_start = vec![[0.0; NUM_CATEGORIES]; nz];
        m.aux.eps_nuc_categories = vec![[0.0; NUM_CATEGORIES]; nz];
        m.eps_nuc_neu_total = vec![0.0; nz];
        m.non_nuc_neu = vec![0.0; nz];
        m.aux.burn_num_iters = vec![0; nz];
        m.mixing_type = vec![MixingType::NoMixing; nz];
        m.scale_height = vec![1.0e9; nz];
        m.sig = vec![0.0; nz];
        m.d_mix = vec![0.0; nz];
        m.xa_old = vec![0.0; nz * NSP];
        m.dxdt_nuc = vec![0.0; nz * NSP];
        m.xh_mass = vec![0.0; nz];
        m.v_start = vec![0.0; nz];
        m.u_start = vec![0.0; nz];
        m.aux.abs_du_div_cs = vec![1.0e99; nz];
        m.aux.abs_du_plus_cs = vec![1.0e99; nz];

        for k in 0..nz {
            let kf = k + 1;
            m.dq[k] = o.input(case, &format!("dq{kf}"));
            m.dm[k] = o.input(case, &format!("dm{kf}"));
            m.q[k] = o.input(case, &format!("q{kf}"));
            m.m[k] = o.input(case, &format!("m{kf}"));
            m.lnd[k] = o.input(case, &format!("lnd{kf}"));
            m.lnd_start[k] = o.input(case, &format!("lnd_start{kf}"));
            m.lnd_old[k] = o.input(case, &format!("lnd_old{kf}"));
            m.ln_t[k] = o.input(case, &format!("lnT{kf}"));
            m.ln_t_start[k] = o.input(case, &format!("lnT_start{kf}"));
            // `s% T_start(k) = exp(s% lnT_start(k))` (oracle driver
            // `benchmarks/fortran_mesa/star_step_r2_oracles/star_step_r2_timestep.inc`,
            // line 896).
            m.aux.t_start[k] = spyres_math::exp(m.ln_t_start[k]);
            m.ln_t_old[k] = o.input(case, &format!("lnT_old{kf}"));
            m.t[k] = spyres_math::exp(m.ln_t[k]);
            m.ln_r[k] = o.input(case, &format!("lnR{kf}"));
            m.ln_r_start[k] = o.input(case, &format!("lnR_start{kf}"));
            m.ln_r_old[k] = o.input(case, &format!("lnR_old{kf}"));
            m.r[k] = o.input(case, &format!("r{kf}"));
            m.ln_peos[k] = o.input(case, &format!("lnPeos{kf}"));
            m.ln_peos_start[k] = o.input(case, &format!("lnPeos_start{kf}"));
            m.ln_e[k] = o.input(case, &format!("lnE{kf}"));
            m.energy[k] = o.input(case, &format!("energy{kf}"));
            m.energy_start[k] = o.input(case, &format!("energy_start{kf}"));
            m.lum[k] = o.input(case, &format!("L{kf}"));
            m.lum_start[k] = o.input(case, &format!("L_start{kf}"));
            m.ye[k] = o.input(case, &format!("ye{kf}"));
            m.ye_start[k] = o.input(case, &format!("ye_start{kf}"));
            m.eps_nuc[k] = o.input(case, &format!("eps_nuc{kf}"));
            m.eps_nuc_start[k] = o.input(case, &format!("eps_nuc_start{kf}"));
            m.aux.eps_nuc_categories[k][0] =
                o.input(case, &format!("eps_nuc_cat_pp{kf}"));
            m.aux.eps_nuc_categories[k][1] =
                o.input(case, &format!("eps_nuc_cat_cno{kf}"));
            m.aux.eps_nuc_categories[k][2] =
                o.input(case, &format!("eps_nuc_cat_3alf{kf}"));
            m.aux.eps_nuc_categories[k][3] =
                o.input(case, &format!("eps_nuc_cat_burn_c{kf}"));
            m.aux.eps_nuc_categories[k][20] =
                o.input(case, &format!("eps_nuc_cat_photo{kf}"));
            m.lum_by_category_start[k][0] =
                o.input(case, &format!("lum_cat_start_pp{kf}"));
            m.lum_by_category_start[k][1] =
                o.input(case, &format!("lum_cat_start_cno{kf}"));
            m.sig[k] = o.input(case, &format!("sig{kf}"));
            m.d_mix[k] = o.input(case, &format!("D_mix{kf}"));
            m.aux.burn_num_iters[k] =
                o.input_int(case, &format!("burn_num_iters{kf}")) as usize;
            m.csound[k] = o.input(case, &format!("csound{kf}"));
            m.v[k] = o.input(case, &format!("v{kf}"));
            m.aux.abs_du_plus_cs[k] =
                o.input(case, &format!("abs_du_plus_cs{kf}"));
            for j in 0..NSP {
                let jf = j + 1;
                m.xa[k * NSP + j] = o.input(case, &format!("xa{jf}_{kf}"));
                m.xa_old[k * NSP + j] =
                    o.input(case, &format!("xa_old{jf}_{kf}"));
                m.dxdt_nuc[k * NSP + j] =
                    o.input(case, &format!("dxdt_nuc{jf}_{kf}"));
            }
            m.xh_mass[k] = m.xa[k * NSP];
        }

        m
    }
}

use oracle::Oracle;
use spyres_const::{ONE_THIRD, TWO_THIRDS};
use spyres_star::hydro::rotation::{
    eval_fp_ft, eval_fp_ft_single, eval_fp_ft_single_dual, eval_i_rot,
    eval_i_rot_dual, get1_am_sig, re_from_rpsi_factor, roche_a, roche_c,
    roche_sigmoid, rpsi_from_re_factor, set1_i_rot, set_i_rot,
    set_i_rot_from_omega_and_j_rot, set_j_rot, set_omega,
    update1_i_rot_from_xh, use_xh_to_update_i_rot,
    use_xh_to_update_i_rot_and_j_rot, w_div_w_roche_jrot, w_div_w_roche_omega,
};
use spyres_star::{
    apply_uniform_rotation, get_rotation_sigmas, set_rotation_info,
    StarControls, StarJobControls, StarModel,
};

/// Case-id prefixes; every TSV row must belong to exactly one of them.
const PREFIXES: [&str; 12] = [
    "hr_", "ov_", "gd_", "ti_", "ev_", "mx_", "df_", "rm_", "jf_", "wn_",
    "cl_", "ts_",
];

/// Cells in every `hr_*` star case (`NZ_MAX` in the generator).
const HR_NZ: usize = 8;

#[test]
fn every_row_belongs_to_a_test() {
    let o = Oracle::load();
    o.assert_prefixes_cover(&PREFIXES);
}

#[test]
fn hydro_rotation_roche_fits_match_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_ac_") {
        let o2 = o.input(&case, "o2");
        let o4 = o.input(&case, "o4");
        let o6 = o.input(&case, "o6");
        let olt = o.input(&case, "o_log_term");
        o.expect(&case, "A", roche_a(o4, o6, olt));
        o.expect(&case, "C", roche_c(o2, o4, o6, olt));
    }
    o.finish("hr_ac_");
}

#[test]
fn hydro_rotation_w_div_w_roche_matches_mesa() {
    let o = Oracle::load();
    let mut saw_sigmoid = false;
    for case in o.cases_with_prefix("hr_wroche_") {
        let rpsi = o.input(&case, "rpsi");
        let mphi = o.input(&case, "mphi");
        let cgrav = o.input(&case, "cgrav");
        let max_w = o.input(&case, "max_w");
        let max_w2 = o.input(&case, "max_w2");
        let flag = o.input_bool(&case, "w_div_wc_flag");
        let omega = o.input(&case, "omega");
        let jrot = o.input(&case, "jrot");
        let w_om =
            w_div_w_roche_omega(rpsi, mphi, omega, cgrav, max_w, max_w2, flag);
        o.expect(&case, "w_from_omega", w_om);
        o.expect(
            &case,
            "w_from_jrot",
            w_div_w_roche_jrot(rpsi, mphi, jrot, cgrav, max_w, max_w2, flag),
        );
        let rpsi_lim1 = spyres_math::pow(max_w, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(max_w),
                spyres_math::pow4(max_w),
                spyres_math::pow6(max_w),
            );
        let rpsi_lim2 = spyres_math::pow(max_w2, TWO_THIRDS)
            * rpsi_from_re_factor(
                spyres_math::pow2(max_w2),
                spyres_math::pow4(max_w2),
                spyres_math::pow6(max_w2),
            );
        let dimless_rpsi = rpsi * spyres_math::pow(omega.abs(), TWO_THIRDS)
            / spyres_math::pow(cgrav * mphi, ONE_THIRD);
        if flag && dimless_rpsi.abs() > rpsi_lim1 {
            let capped =
                roche_sigmoid(dimless_rpsi.abs(), rpsi_lim1, rpsi_lim2);
            assert!(capped >= rpsi_lim1 && capped <= rpsi_lim2);
            saw_sigmoid = true;
        }
    }
    assert!(
        saw_sigmoid,
        "expected at least one sigmoid-capped hr_wroche case"
    );
    o.finish("hr_wroche_");
}

#[test]
fn hydro_rotation_eval_i_rot_matches_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_evalirot_") {
        let simple = o.input_bool(&case, "simple_i_rot_flag");
        let r00 = o.input(&case, "r00");
        let w = o.input(&case, "w_div_w_crit_roche");
        let ir = eval_i_rot_dual(r00, w, simple);
        assert_eq!(eval_i_rot(r00, w, simple).to_bits(), ir.val.to_bits());
        o.expect(&case, "i_rot", ir.val);
        o.expect(&case, "d_i_rot_dw_div_wc", ir.d1[0]);
        o.expect(&case, "d_i_rot_dlnR", ir.d1[1]);
    }
    o.finish("hr_evalirot_");
}

/// Builds the `fill_rotation_star` state of `case` (generator
/// `gen_star_step_r2_oracles.f90`), reading every field from its `in` rows.
fn rotation_model(o: &Oracle, case: &str) -> StarModel {
    let mut ctrl = StarControls {
        rotation_flag: true,
        w_div_wc_flag: o.input_bool(case, "w_div_wc_flag"),
        ..StarControls::default()
    };
    ctrl.mix_wind.simple_i_rot_flag = o.input_bool(case, "simple_i_rot_flag");
    ctrl.mix_wind.w_div_wcrit_max = o.input(case, "w_div_wcrit_max");
    ctrl.mix_wind.w_div_wcrit_max2 = o.input(case, "w_div_wcrit_max2");
    let mut m =
        StarModel::new(HR_NZ, vec![1], StarJobControls::default(), ctrl);
    m.xmstar = o.input(case, "xmstar");
    m.mstar = m.xmstar;
    for k in 0..HR_NZ {
        let kf = k + 1;
        m.dq[k] = o.input(case, &format!("dq{kf}"));
        m.dm[k] = o.input(case, &format!("dm{kf}"));
        m.m[k] = o.input(case, &format!("m{kf}"));
        m.r[k] = o.input(case, &format!("r{kf}"));
        m.ln_r[k] = o.input(case, &format!("lnR{kf}"));
        m.cgrav[k] = o.input(case, &format!("cgrav{kf}"));
        m.rho[k] = o.input(case, &format!("rho{kf}"));
        m.j_rot[k] = o.input(case, &format!("j_rot{kf}"));
        m.omega[k] = o.input(case, &format!("omega{kf}"));
        m.aux.w_div_wc[k] = o.input(case, &format!("w_div_w_crit_roche{kf}"));
        m.aux.am_nu_j[k] = o.input(case, &format!("am_nu_j{kf}"));
        m.aux.am_nu_omega[k] = o.input(case, &format!("am_nu_omega{kf}"));
        m.aux.am_sig_j[k] = 0.0;
        m.aux.am_sig_omega[k] = 0.0;
    }
    m
}

/// Compares the `emit_rotation_state` rows of `case`. `i_rot`'s
/// `w_div_wc` partial and `eval_fp_ft`'s `r_polar` / `r_equatorial` are not
/// stored on `StarModel`, so they are compared through `eval_i_rot_dual` and
/// `eval_fp_ft` at the model's final `r` and `w_div_wc`.
fn expect_rotation_state(o: &Oracle, case: &str, m: &StarModel, with_fp: bool) {
    let simple = m.controls.mix_wind.simple_i_rot_flag;
    for k in 0..HR_NZ {
        let kf = k + 1;
        o.expect(case, &format!("w_div_w_crit_roche{kf}"), m.aux.w_div_wc[k]);
        o.expect(case, &format!("i_rot{kf}"), m.aux.i_rot[k]);
        o.expect(case, &format!("d_i_rot_dlnR{kf}"), m.aux.d_i_rot_dlnr[k]);
        o.expect(case, &format!("omega{kf}"), m.omega[k]);
        o.expect(case, &format!("j_rot{kf}"), m.j_rot[k]);
        if with_fp {
            let ir = eval_i_rot_dual(m.r[k], m.aux.w_div_wc[k], simple);
            o.expect(case, &format!("d_i_rot_dw_div_wc{kf}"), ir.d1[0]);
            o.expect(case, &format!("fp_rot{kf}"), m.aux.fp_rot[k]);
            o.expect(
                case,
                &format!("d_fp_rot_dw_div_wc{kf}"),
                m.aux.d_fp_rot_dw_div_wc[k],
            );
            o.expect(case, &format!("ft_rot{kf}"), m.aux.ft_rot[k]);
            o.expect(
                case,
                &format!("d_ft_rot_dw_div_wc{kf}"),
                m.aux.d_ft_rot_dw_div_wc[k],
            );
            let (fp, ft, r_polar, r_equatorial) =
                eval_fp_ft(m.r[k], m.aux.w_div_wc[k]);
            let (fp_s, ft_s) = eval_fp_ft_single(m.aux.w_div_wc[k]);
            let (fp_d, ft_d) = eval_fp_ft_single_dual(m.aux.w_div_wc[k]);
            assert_eq!(fp_s.to_bits(), fp.to_bits(), "{case} fp_s {kf}");
            assert_eq!(ft_s.to_bits(), ft.to_bits(), "{case} ft_s {kf}");
            assert_eq!(fp_d.val.to_bits(), fp.to_bits(), "{case} fp_d {kf}");
            assert_eq!(ft_d.val.to_bits(), ft.to_bits(), "{case} ft_d {kf}");
            if m.controls.w_div_wc_flag {
                assert_eq!(
                    fp_d.d1[0].to_bits(),
                    m.aux.d_fp_rot_dw_div_wc[k].to_bits(),
                    "{case} dfp_d {kf}"
                );
                assert_eq!(
                    ft_d.d1[0].to_bits(),
                    m.aux.d_ft_rot_dw_div_wc[k].to_bits(),
                    "{case} dft_d {kf}"
                );
            }
            let w = m.aux.w_div_wc[k];
            let r_eq_raw = m.r[k]
                * re_from_rpsi_factor(
                    spyres_math::pow2(w),
                    spyres_math::pow4(w),
                    spyres_math::pow6(w),
                );
            let r_eq_direct = spyres_autodiff::f_max_mesa(m.r[k], r_eq_raw);
            assert_eq!(r_eq_direct.to_bits(), r_equatorial.to_bits());
            assert_eq!(
                fp.to_bits(),
                m.aux.fp_rot[k].to_bits(),
                "{case} fp {kf}"
            );
            assert_eq!(
                ft.to_bits(),
                m.aux.ft_rot[k].to_bits(),
                "{case} ft {kf}"
            );
            o.expect(case, &format!("r_polar{kf}"), r_polar);
            o.expect(case, &format!("r_equatorial{kf}"), r_equatorial);
        }
    }
}

#[test]
fn hydro_rotation_set_rotation_info_matches_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_rotinfo_") {
        let mut m = rotation_model(&o, &case);
        let skip = case == "hr_rotinfo_skipw";
        let mut m_direct = m.clone();
        set_rotation_info(&mut m, skip);
        expect_rotation_state(&o, &case, &m, true);

        set_i_rot(&mut m_direct, skip);
        set_omega(&mut m_direct);
        let r0 = m_direct.r[0];
        set1_i_rot(&mut m_direct, 0, r0);
        assert_eq!(m_direct.aux.i_rot[0].to_bits(), m.aux.i_rot[0].to_bits());
        for k in 0..HR_NZ {
            assert_eq!(m_direct.omega[k].to_bits(), m.omega[k].to_bits());
        }
    }
    o.finish("hr_rotinfo_");
}

#[test]
fn hydro_rotation_set_i_rot_matches_mesa() {
    let o = Oracle::load();
    let case = "hr_seti_skipw";
    let mut m = rotation_model(&o, case);
    set_i_rot(&mut m, true);
    expect_rotation_state(&o, case, &m, false);
    o.finish("hr_seti_");
}

#[test]
fn hydro_rotation_use_xh_to_update_i_rot_matches_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_xh_irot_") {
        let mut m = rotation_model(&o, &case);
        if case.starts_with("hr_xh_irot_jrot_") {
            use_xh_to_update_i_rot_and_j_rot(&mut m);
        } else {
            use_xh_to_update_i_rot(&mut m);
        }
        expect_rotation_state(&o, &case, &m, false);

        let mut m_up = m.clone();
        update1_i_rot_from_xh(&mut m_up, 0);
        assert_eq!(m_up.aux.i_rot[0].to_bits(), m.aux.i_rot[0].to_bits());
        if case.starts_with("hr_xh_irot_jrot_") {
            let mut m_j = m.clone();
            set_j_rot(&mut m_j);
            for k in 0..HR_NZ {
                assert_eq!(m_j.j_rot[k].to_bits(), m.j_rot[k].to_bits());
            }
        }
    }
    o.finish("hr_xh_irot_");
}

#[test]
fn hydro_rotation_i_rot_from_omega_and_j_rot_matches_mesa() {
    let o = Oracle::load();
    let case = "hr_irot_from_om_j";
    let mut m = rotation_model(&o, case);
    set_i_rot_from_omega_and_j_rot(&mut m);
    for k in 0..HR_NZ {
        let kf = k + 1;
        o.expect(case, &format!("i_rot{kf}"), m.aux.i_rot[k]);
        o.expect(case, &format!("d_i_rot_dlnR{kf}"), m.aux.d_i_rot_dlnr[k]);
    }
    o.finish("hr_irot_from_om_j");
}

#[test]
fn hydro_rotation_set_uniform_omega_matches_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_uniform_") {
        let mut m = rotation_model(&o, &case);
        let omega0 = o.input(&case, "omega0");
        m.override_controls_with("test:r2_star_step", "test setup", |__cfg| {
            __cfg.rotation_flag = true;
        }).unwrap();
        apply_uniform_rotation(&mut m, omega0);
        expect_rotation_state(&o, &case, &m, true);
    }
    o.finish("hr_uniform_");
}

#[test]
fn hydro_rotation_get_rotation_sigmas_matches_mesa() {
    let o = Oracle::load();
    for case in o.cases_with_prefix("hr_sigmas_") {
        let mut m = rotation_model(&o, &case);
        m.override_controls_with("test:r2_star_step", "test setup", |__cfg| {
            __cfg.mix_wind.am_sig_term_limit = o.input(&case, "am_sig_term_limit");
        }).unwrap();
        let dt = o.input(&case, "dt");
        // MESA `get_rotation_sigmas(s, 1, nz, dt, ierr)`: 1-based inclusive
        // `1..nz` is the 0-based half-open `0..nz`.
        get_rotation_sigmas(&mut m, 0, HR_NZ, dt);
        let am_nu_j = m.aux.am_nu_j.clone();
        let mut direct_sig_j = vec![0.0_f64; HR_NZ];
        get1_am_sig(&m, 0, HR_NZ, &am_nu_j, &mut direct_sig_j, dt);
        for k in 0..HR_NZ {
            assert_eq!(direct_sig_j[k].to_bits(), m.aux.am_sig_j[k].to_bits());
            let kf = k + 1;
            o.expect(&case, &format!("am_sig_j{kf}"), m.aux.am_sig_j[k]);
            o.expect(
                &case,
                &format!("am_sig_omega{kf}"),
                m.aux.am_sig_omega[k],
            );
        }
    }
    o.finish("hr_sigmas_");
}

#[test]
fn overshoot_matches_mesa() {
    let o = Oracle::load();
    mix_misc::run_overshoot(&o);
    o.finish("ov_");
}

#[test]
fn gravity_darkening_matches_mesa() {
    let o = Oracle::load();
    mix_misc::run_gravity_darkening(&o);
    o.finish("gd_");
}

#[test]
fn turb_excess_alpha_matches_mesa() {
    let o = Oracle::load();
    mix_misc::run_turb_excess(&o);
    o.finish("ti_");
}

#[test]
fn evolve_set_age_matches_mesa() {
    let o = Oracle::load();
    mix_misc::run_evolve_age(&o);
    o.finish("ev_");
}

#[test]
fn mix_info_matches_mesa() {
    let o = Oracle::load();
    mix_info::run_mix_info(&o);
    o.finish("mx_");
}

#[test]
fn diffusion_procs_match_mesa() {
    let o = Oracle::load();
    mix_info::run_diffusion_procs(&o);
    o.finish("df_");
}

#[test]
fn timestep_controller_matches_mesa() {
    let o = Oracle::load();
    timestep::run(&o);
    o.finish("ts_");
}

#[test]
fn rotmix_matches_mesa() {
    let o = Oracle::load();
    batch4::run_rotmix(&o);
    o.finish("rm_");
}

#[test]
fn hydro_rotation_jflux_matches_mesa() {
    let o = Oracle::load();
    batch4::run_jflux(&o);
    o.finish("jf_");
}

#[test]
fn winds_set_mdot_matches_mesa() {
    let o = Oracle::load();
    batch4::run_winds_set_mdot(&o);
    o.finish("wn_");
}

#[test]
fn check_limits_matches_mesa() {
    let o = Oracle::load();
    batch4::run_check_limits(&o);
    o.finish("cl_");
}
