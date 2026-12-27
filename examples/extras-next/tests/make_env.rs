// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_env`'s envelope built by its hook (`#2225`): the model the run
//! starts from is the model its file holds.

use spyres_extras_next::{CaseValues, MakeEnv};
use spyres_next_lab::intake::{CaseConfig, Report};
use spyres_next_star::hooks::StarHooks;
use spyres_next_star::init_mod::{load_mod_str, StartOverrides};
use spyres_next_star::species::Species;
use spyres_next_star::write_mod::{format_mod, ModMeta};

struct FromReport<'a>(&'a Report);

impl CaseValues for FromReport<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .map(|l| l.value.clone())
    }
}

/// The bits by which two values differ.
fn ulps(a: f64, b: f64) -> u64 {
    a.to_bits().abs_diff(b.to_bits())
}

/// The built envelope written by the run's writer and read back is the
/// model the run started from, except where the writer derives what MESA
/// writes as held: `write_mod` writes `xmstar` as the sum of the cell
/// masses and `dq` as each mass over that sum
/// (`crates/spyres-next-star/src/write_mod.rs:326-337`), where MESA's
/// `write_model` writes `s% xmstar` and `s% dq(k)` themselves
/// (`star/private/write_model.f90:132, 195`). The cell masses read back
/// then differ from the built ones by at most one unit in the last place,
/// and `xmstar` by the rounding of the sum. Every other value is the
/// same to the bit.
#[test]
fn the_built_envelope_read_back_from_its_file_differs_only_in_the_writers_derived_masses(
) {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs.join("star/test_suite/make_env/inlist_env_header");
    let mut read = CaseConfig::read_with(&header, &inputs, true).unwrap();
    let mut env = MakeEnv::from_values(&FromReport(&read.report)).unwrap();
    read.apply_declaration(env.declaration()).unwrap();
    let case = read.judge(&[]).unwrap();
    let ov = StartOverrides::default();
    let loaded = env.start_model(&case.config, &ov).unwrap().unwrap();
    assert_eq!(loaded.state.n_zones(), 1500);
    let sp = Species::of_net_in_dir(&loaded.header.net_name, None).unwrap();
    let mut meta =
        ModMeta::new(&loaded.header.net_name, loaded.header.initial_z);
    meta.teff = loaded.header.teff;
    let text = format_mod(&loaded.state, &sp, &meta).unwrap();
    let mut back = load_mod_str(&text, &sp, &ov).unwrap();
    for (k, (a, b)) in loaded.state.dm.iter().zip(&back.state.dm).enumerate() {
        assert!(
            ulps(*a, *b) <= 1,
            "cell {}: dm {a:e} read back {b:e}",
            k + 1
        );
    }
    let (xa, xb) = (loaded.header.xmstar.unwrap(), back.header.xmstar.unwrap());
    let sum: f64 = loaded.state.dm.iter().sum();
    assert_eq!(xb, sum);
    assert!(ulps(xa, xb) <= 1, "xmstar {xa:e} read back {xb:e}");
    back.state.dm.clone_from(&loaded.state.dm);
    back.header.xmstar = loaded.header.xmstar;
    assert_eq!(back, loaded);
}
