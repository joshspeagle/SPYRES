// SPDX-License-Identifier: GPL-3.0-or-later
//! `private_load_suzuki_tables` (`rates/private/suzuki_tables.f90:367-553`)
//! on MESA's own `data/rates_data/suzuki/Suzuki2016.h5` (the `rates_data`
//! bundle), compared with the module state a real MESA 26.4.1 run builds
//! from the same file
//! (`benchmarks/fortran_mesa/rates_oracles/gen_suzuki_tables_oracle.f90`).

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_rates::rates_state::{create_weak_dict_key, MesaDirs, RatesState};

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn hexes(s: &str) -> Vec<u64> {
    s.split(',').map(hex).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn test_suzuki_tables_state_matches_mesa_bit_for_bit() {
    let data_dir = spyres_utils::resolve_spyres_data_dir();
    let h5 = data_dir.join("rates_data/suzuki/Suzuki2016.h5");
    if !h5.is_file() {
        assert!(
            !spyres_utils::require_zero_skips_enabled(),
            "missing {} (run `spyres data fetch --bundle rates_data`)",
            h5.display()
        );
        return;
    }
    let oracle = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_suzuki_tables_oracle.tsv",
    );
    let text = std::fs::read_to_string(&oracle).unwrap();

    let mut st = RatesState::new(MesaDirs {
        mesa_data_dir: data_dir.to_string_lossy().into_owned(),
        mesa_caches_dir: String::new(),
        mesa_temp_caches_dir: String::new(),
        use_mesa_temp_cache: false,
        work_dir: std::env::temp_dir(),
    });
    st.private_load_suzuki_tables(NuclideCatalog::builtin_ref())
        .expect("private_load_suzuki_tables");
    let dict = st.suzuki_reactions_dict.as_ref().expect("dict");

    let mut rows = 0_usize;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let fld: Vec<&str> = line.split('\t').collect();
        let num = |k: usize| fld[k].parse::<usize>().unwrap();
        match fld[0] {
            "count" => assert_eq!(st.suzuki_reactions_tables.len(), num(1)),
            "rxn" => {
                let ri = num(1) - 1;
                assert_eq!(st.suzuki_lhs_nuclide_name[ri], fld[2], "{line}");
                assert_eq!(st.suzuki_rhs_nuclide_name[ri], fld[3], "{line}");
                assert_eq!(
                    st.suzuki_lhs_nuclide_id[ri].to_string(),
                    fld[4],
                    "{line}"
                );
                assert_eq!(
                    st.suzuki_rhs_nuclide_id[ri].to_string(),
                    fld[5],
                    "{line}"
                );
                let key = create_weak_dict_key(fld[2], fld[3]);
                assert_eq!(
                    dict.lookup(&key).unwrap_or(-1).to_string(),
                    fld[6],
                    "{line}"
                );
            }
            "flags" => {
                let tab = &st.suzuki_reactions_tables[num(1) - 1];
                assert_eq!(tab.has_capture_data, fld[2] == "T", "{line}");
                assert_eq!(tab.has_decay_data, fld[3] == "T", "{line}");
            }
            "logTs" => {
                assert_eq!(
                    bits(&st.suzuki_reactions_tables[num(1) - 1].log_ts),
                    hexes(fld[2])
                );
            }
            "lYeRhos" => {
                assert_eq!(
                    bits(&st.suzuki_reactions_tables[num(1) - 1].ly_e_rhos),
                    hexes(fld[2])
                );
            }
            "col" => {
                let tab = &st.suzuki_reactions_tables[num(1) - 1];
                let col = num(2);
                let (nt, nr) = (tab.num_t, tab.num_ly_e_rho);
                let mut dig = 0_u64;
                for ir in 0..nr {
                    for it in 0..nt {
                        let pos = it + nt * ir;
                        let word = tab.data[tab.index(it, ir, col)].to_bits();
                        dig ^=
                            word.rotate_left(u32::try_from(pos % 64).unwrap());
                    }
                }
                assert_eq!(dig, hex(fld[3]), "digest {line}");
                let samples = [
                    tab.data[tab.index(0, 0, col)],
                    tab.data[tab.index(nt - 1, 0, col)],
                    tab.data[tab.index(0, nr - 1, col)],
                    tab.data[tab.index(
                        nt.div_ceil(2) - 1,
                        nr.div_ceil(2) - 1,
                        col,
                    )],
                ];
                assert_eq!(bits(&samples), hexes(fld[4]), "samples {line}");
            }
            other => panic!("unknown oracle row {other}"),
        }
        rows += 1;
    }
    assert_eq!(rows, 1 + 69 * (1 + 1 + 2 + 12));
}
