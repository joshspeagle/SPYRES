//! Prints the reaction structure of a frozen network (exploration only).
use spyres_net::NetGeneralInfo;
fn main() {
    let name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "basic.net".into());
    let g = NetGeneralInfo::from_name(&name).expect("net");
    println!(
        "{} isos={} rx={} wk={} approx21={}",
        name, g.num_isos, g.num_reactions, g.num_wk_reactions, g.doing_approx21
    );
    println!("chem_id={:?}", g.chem_id);
    for i in 0..g.num_reactions {
        let r = &g.reactions[i];
        println!("{i:3} {:28} op={} rev={} in={:?}x{:?} out={:?}x{:?} rho_exp={} ye={} scr={:?} wk={:?} q={} qneu={} kind={:?} rk={:?} rev_id={} wki={}",
            r.name, r.op_code, r.is_reverse, r.in_iso, r.in_num, r.out_iso, r.out_num, r.rho_exp, r.ye_exp, r.screening_isos, r.weak_isos, r.std_q, r.std_qneu,
            g.reaction_kind[i], g.reaction_reaclib_kind[i], g.reverse_id_for_kind_ne_other[i], g.weak_reaction_index[i]);
    }
}
