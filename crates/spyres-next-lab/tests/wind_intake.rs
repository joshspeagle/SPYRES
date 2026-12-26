// SPDX-License-Identifier: GPL-3.0-or-later
//! The wind schemes and factors at intake (`#2225`, the 12M keys, patch
//! B): every MESA scheme but `other` is honoured with its factor, a
//! factor no set scheme reads is inert, and `other`, `use_other_wind` and
//! an unknown name are refused by name. The kernels and the join are
//! checked against the frozen engine in `spyres-next-star`'s
//! `wind_schemes_oracle`.

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_micro::consts::{LSUN, MSUN, SECYER};
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::winds::{
    eval_mdot, DutchLowTScheme, WindScheme, WindStarInputs,
};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn class_of<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.name == name)
        .unwrap_or_else(|| panic!("{name} not in the report"))
        .class
}

#[test]
fn the_core_collapse_cases_take_their_dutch_winds_and_t_center_gate() {
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        let w = &c.config.winds;
        assert_eq!(w.hot_wind_scheme, WindScheme::Dutch);
        assert_eq!(w.cool_wind_rgb_scheme, WindScheme::Dutch);
        assert_eq!(w.cool_wind_agb_scheme, WindScheme::Dutch);
        assert_eq!(w.dutch_scaling_factor, 0.0);
        assert_eq!(w.dutch_wind_lowt_scheme, DutchLowTScheme::DeJager);
        assert_eq!(w.max_t_center_for_any_mass_loss, 1.1e9);
        assert_eq!(w.max_t_center_for_full_mass_loss, 1.0e9);
        for k in [
            "hot_wind_scheme",
            "cool_wind_rgb_scheme",
            "cool_wind_agb_scheme",
            "max_t_center_for_any_mass_loss",
        ] {
            assert!(
                matches!(class_of(&c, k), Class::Honoured(_)),
                "{case}: {k} is {:?}",
                class_of(&c, k)
            );
        }
        // The low-T scheme is read only with a non-zero Dutch factor.
        assert!(matches!(
            class_of(&c, "dutch_wind_lowt_scheme"),
            Class::Inert(_) | Class::AtDefault(_) | Class::NotLookedAt
        ));
        let refused = c.report.refused_keys();
        for k in [
            "hot_wind_scheme",
            "cool_wind_rgb_scheme",
            "cool_wind_agb_scheme",
            "dutch_scaling_factor",
            "max_t_center_for_any_mass_loss",
        ] {
            assert!(!refused.contains(k), "{case}: {k}");
        }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, controls: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_wind_intake_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("head"),
            format!(
                "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                 &controls\n{controls}/\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("src/run_star_extras.f90"),
            "subroutine extras_check_model(id)\nend subroutine\n",
        )
        .unwrap();
        Self(dir)
    }
    fn read(&self) -> CaseConfig {
        CaseConfig::read(&self.0.join("head"), &inputs()).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in ["head", "src/run_star_extras.f90"] {
            let _ = std::fs::remove_file(self.0.join(f));
        }
        let _ = std::fs::remove_dir(self.0.join("src"));
        let _ = std::fs::remove_dir(&self.0);
    }
}

#[test]
fn each_scheme_sets_its_factor_and_a_factor_no_scheme_reads_is_inert() {
    for (word, scheme, factor) in [
        ("Vink", WindScheme::Vink, "Vink_scaling_factor"),
        ("de Jager", WindScheme::DeJager, "de_Jager_scaling_factor"),
        ("van Loon", WindScheme::VanLoon, "van_Loon_scaling_factor"),
        (
            "Nieuwenhuijzen",
            WindScheme::Nieuwenhuijzen,
            "Nieuwenhuijzen_scaling_factor",
        ),
        (
            "Bjorklund",
            WindScheme::Bjorklund,
            "Bjorklund_scaling_factor",
        ),
        ("Dutch", WindScheme::Dutch, "Dutch_scaling_factor"),
    ] {
        let s = Scratch::new(
            "scheme",
            &format!(
                "  hot_wind_scheme = '{word}'\n  {factor} = 0.7d0\n  \
                 Reimers_scaling_factor = 0.5d0\n"
            ),
        );
        let c = s.read();
        assert_eq!(c.config.winds.hot_wind_scheme, scheme, "{word}");
        let lower = factor.to_ascii_lowercase();
        assert!(
            matches!(class_of(&c, &lower), Class::Honoured(_)),
            "{word}: {:?}",
            class_of(&c, &lower)
        );
        assert!(
            matches!(class_of(&c, "reimers_scaling_factor"), Class::Inert(_)),
            "{word}: the Reimers factor with no Reimers scheme"
        );
        let refused = c.report.refused_keys();
        assert!(
            !refused.contains("hot_wind_scheme")
                && !refused.contains(lower.as_str()),
            "{word}: {refused:?}"
        );
    }
}

#[test]
fn the_dutch_factor_sets_the_engine_wind_and_turns_on_its_low_t_scheme() {
    let s = Scratch::new(
        "dutch",
        "  cool_wind_RGB_scheme = 'Dutch'\n  Dutch_scaling_factor = 0.4d0\n  \
         Dutch_wind_lowT_scheme = 'van Loon'\n",
    );
    let c = s.read();
    let w = &c.config.winds;
    assert_eq!(w.cool_wind_rgb_scheme, WindScheme::Dutch);
    assert_eq!(w.dutch_scaling_factor, 0.4);
    assert_eq!(w.dutch_wind_lowt_scheme, DutchLowTScheme::VanLoon);
    assert!(matches!(
        class_of(&c, "dutch_wind_lowt_scheme"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.reimers_eta, 0.0);
}

#[test]
fn other_use_other_wind_and_unknown_names_are_refused_by_name() {
    for (tag, controls, key) in [
        ("other", "  hot_wind_scheme = 'other'\n", "hot_wind_scheme"),
        (
            "unknown",
            "  cool_wind_AGB_scheme = 'Kudritzki'\n",
            "cool_wind_agb_scheme",
        ),
        (
            "use_other",
            "  hot_wind_scheme = 'Vink'\n  use_other_wind = .true.\n",
            "use_other_wind",
        ),
    ] {
        let c = Scratch::new(tag, controls).read();
        assert!(
            c.report.refused_keys().contains(key),
            "{tag}: {:?}",
            c.report.refused_keys()
        );
    }
}

/// MESA's own wind on an allowed star with a wind (`c13_pocket`, Reimers
/// RGB with eta 0.5 and Blocker AGB with eta 0.05): MESA evaluates the
/// wind of a step from the photosphere of the state that starts it
/// (`evolve.f90:427`), which with `tau_factor >= 1` is the outer face
/// (`star_utils.f90:1149-1151`), so the history row of model `k` (`log_L`,
/// `log_Teff`, `star_mass`, the centre's `h1` and `he4`) holds every
/// input of the wind of model `k + 1`. The engine's wind kernels and join
/// with the case's settings reproduce MESA's `log_abs_mdot` of models 2
/// and 3 to the 17 printed digits of the frozen engine's history, which
/// is MESA's bit for bit.
#[test]
fn the_c13_pocket_wind_from_one_row_is_mesas_wind_of_the_next_model() {
    let Ok(root) = std::env::var("SPYRES_LAB_CAPTURES") else {
        assert!(
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0"),
            "SPYRES_LAB_CAPTURES unset: set it to the lab capture root, or \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        return;
    };
    let hist =
        std::fs::read_to_string(PathBuf::from(root).join(
            "star/c13_pocket/p1_start/trace/LOGS_c13_pocket/history.data",
        ))
        .unwrap();
    let lines: Vec<&str> = hist.lines().collect();
    let names: Vec<&str> = lines[5].split_whitespace().collect();
    let rows: Vec<Vec<f64>> = lines[6..]
        .iter()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    let col = |n: &str| names.iter().position(|x| *x == n).unwrap();
    let h =
        inputs().join("star/test_suite/c13_pocket/inlist_c13_pocket_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    let w = c.config.effective_winds();
    assert_eq!(w.cool_wind_agb_scheme, WindScheme::Blocker);
    assert!(rows.len() >= 3);
    for k in 0..2 {
        let (row, next) = (&rows[k], &rows[k + 1]);
        let lum = Exact::pow(10.0, row[col("log_L")]) * LSUN;
        let teff = Exact::pow(10.0, row[col("log_Teff")]);
        let mass = row[col("star_mass")] * MSUN;
        let r1 = (lum
            / (spyres_next_star::consts::PI
                * spyres_next_star::consts::A_RAD
                * spyres_next_star::consts::C_LIGHT
                * teff
                * teff
                * teff
                * teff))
            .sqrt();
        let star = WindStarInputs {
            l_surf: lum,
            m_surf: mass,
            r_surf: r1,
            t_surf: teff,
            cgrav_surf: spyres_next_micro::consts::STANDARD_CGRAV,
            surface_h1: 0.7,
            surface_he4: 0.28,
            z_surf: c.config.zbase,
            center_h1: row[col("center_h1")],
            center_he4: row[col("center_he4")],
            prev_ledd: f64::INFINITY,
            starting_t_center: 1.0e8,
            dt: 0.0,
            star_mass_msun: mass / MSUN,
            he_core_mass_msun: 0.0,
            co_core_mass_msun: 0.0,
        };
        let got = -eval_mdot(&w, &star).unwrap().mstar_dot / (MSUN / SECYER);
        let mesa = Exact::pow(10.0, next[col("log_abs_mdot")]);
        let rel = (got - mesa).abs() / mesa;
        eprintln!(
            "model {}: engine {got:.17e} MESA {mesa:.17e} Msun/yr, rel {rel:.2e}",
            next[col("model_number")]
        );
        // The inputs and the result pass through 17 printed digits: each
        // printed log10 near 4 carries up to 5e-17 * 4 of error, 1e-15
        // relative after 10^x. The Blocker wind goes as L^4.2 Teff^-2, so
        // its inputs give at most 4.2e-15 + 2e-15, and the printed
        // log_abs_mdot near -6 another 1.5e-15: under 1e-14 in all.
        assert!(
            rel < 1.0e-14,
            "model {}: rel {rel:e}",
            next[col("model_number")]
        );
    }
}
