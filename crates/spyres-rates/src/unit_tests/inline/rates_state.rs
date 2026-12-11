// SPDX-License-Identifier: GPL-3.0-or-later
use super::*;

#[test]
fn fortran_character_assignment_and_adjustl() {
    assert_eq!(fchar("r_he4_he4_he4_to_c12_and_a_long_tail", 32).len(), 32);
    assert_eq!(fchar("he4   ", 8), "he4");
    assert_eq!(fadjustl("   p", 8), "p");
    // adjustl keeps the string length: blanks moved to the end are cut by
    // the 8-character target only after the text.
    assert_eq!(fadjustl("  al26-1x", 8), "al26-1x");
}

#[test]
fn weak_dict_keys_adjustl_and_truncate() {
    assert_eq!(create_weak_dict_key("  he3", "h3"), "  he3 h3");
    assert_eq!(weak_key_adjustl("  he3", "h3"), "he3 h3");
    assert_eq!(weak_key_adjustl("abcdefghij", "x"), "abcdefgh x");
}

#[test]
fn reaction_name_reads_of_unassigned_entries_fail() {
    let mut st = RatesState::new(MesaDirs {
        mesa_data_dir: String::new(),
        mesa_caches_dir: String::new(),
        mesa_temp_caches_dir: String::new(),
        use_mesa_temp_cache: false,
        work_dir: PathBuf::from("."),
    });
    st.init1_rates_info().expect("set_reaction_names");
    assert_eq!(st.reaction_name_at(1).unwrap(), "r1212");
    assert_eq!(st.reaction_name_at(307).unwrap(), "r_al26-2_to_al26-1");
    st.alloc_and_init_reaction_parameters();
    st.increase_num_reactions();
    assert!(st.reaction_name_at(308).is_err());
    assert_eq!(st.reaction_capacity, 308 * 2 + 1000);
}

#[test]
fn predefined_names_match_the_bundled_catalog() {
    let cat = crate::RatesCatalog::builtin();
    for &(ir, name, _) in &REACTION_NAME_ASSIGNMENTS {
        assert_eq!(cat.reactions[ir - 1].name, name, "ir {ir}");
    }
}
