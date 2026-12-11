// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_parse_reaction_handle` (`rates/private/reaclib_support.f90:265-368`),
//! also reached as `reaclib_parse_handle` (`rates/public/rates_lib.f90:502-510`).

use spyres_chem::NuclideCatalog;

use crate::rates_api::{MAX_NUM_REACTION_INPUTS, MAX_NUM_REACTION_OUTPUTS};

/// Length of the `iso_ids` array every upstream caller passes
/// (`max_num_reaction_inputs + max_num_reaction_outputs`,
/// `rates_initialize.f90:76`).
pub const ISO_IDS_LEN: usize =
    MAX_NUM_REACTION_INPUTS + MAX_NUM_REACTION_OUTPUTS;

/// Outputs of `do_parse_reaction_handle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHandle {
    /// `num_in`.
    pub num_in: usize,
    /// `num_out`.
    pub num_out: usize,
    /// `iso_ids(1:7)`; `None` where the routine left an element unset.
    pub iso_ids: Vec<Option<i32>>,
    /// `op` (`character(len=16)`, trailing blanks removed).
    pub op: String,
    /// `ierr` (0 on success, -1 when the handle does not parse, -2 when
    /// upstream would write past `iso_ids`, which is undefined upstream).
    pub ierr: i32,
}

/// `do_parse_reaction_handle` (`rates/private/reaclib_support.f90:265-368`)
/// with an `iso_ids` of [`ISO_IDS_LEN`] elements.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn do_parse_reaction_handle(
    handle: &str,
    nuclides: &NuclideCatalog,
) -> ParsedHandle {
    let b = handle.as_bytes();
    let at =
        |k: usize| -> u8 { b.get(k.wrapping_sub(1)).copied().unwrap_or(b' ') };
    let sub = |i: usize, j: usize| -> String {
        if j < i {
            return String::new();
        }
        (i..=j).map(|k| char::from(at(k))).collect()
    };
    let cid_of = |s: &str| -> i32 {
        nuclides
            .get_nuclide_index(s)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(-1)
    };
    let mut out = ParsedHandle {
        num_in: 0,
        num_out: 0,
        iso_ids: vec![None; ISO_IDS_LEN],
        op: String::new(),
        ierr: -1,
    };
    let len = b.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
    if at(1) != b'r' || at(2) != b'_' {
        return out;
    }
    let ih1 = cid_of("h1");
    let ihe4 = cid_of("he4");
    let ineut = cid_of("neut");
    let z_of = |id: i32| -> Option<usize> {
        usize::try_from(id)
            .ok()
            .and_then(|u| nuclides.get_by_id(u))
            .map(|e| e.z)
    };
    let mut i = 3usize;
    let mut cnt = 0usize;
    let mut doing_inputs = true;
    let push = |ids: &mut Vec<Option<i32>>, cnt: usize, v: i32| -> bool {
        match ids.get_mut(cnt - 1) {
            Some(slot) => {
                *slot = Some(v);
                true
            }
            None => false,
        }
    };
    while i <= len {
        // `nxt`: j = last character of the token starting at i.
        let mut j = i;
        loop {
            if j >= len {
                break;
            }
            j += 1;
            if at(j) == b'_' {
                j -= 1;
                break;
            }
        }
        let tok = sub(i, j);
        let cid = cid_of(&tok);
        if cid == -1 {
            if doing_inputs {
                out.op = super_fchar(&tok, 16);
                let op = out.op.as_bytes();
                let op1 = op.first().copied().unwrap_or(b' ');
                let op2 = op.get(1).copied().unwrap_or(b' ');
                let mut extra_out = -1;
                if j == i + 1 {
                    let extra_in = match op1 {
                        b'p' => ih1,
                        b'a' => ihe4,
                        b'n' => ineut,
                        b'g' => 0,
                        _ => -1,
                    };
                    if extra_in >= 0 {
                        if extra_in > 0 {
                            cnt += 1;
                            if cnt != 2 {
                                return out;
                            }
                            let Some(id1) = out.iso_ids[0] else {
                                out.ierr = -2;
                                return out;
                            };
                            let (Some(z1), Some(zx)) =
                                (z_of(id1), z_of(extra_in))
                            else {
                                out.ierr = -2;
                                return out;
                            };
                            if z1 >= zx {
                                out.iso_ids[1] = Some(id1);
                                out.iso_ids[0] = Some(extra_in);
                            } else {
                                out.iso_ids[1] = Some(extra_in);
                            }
                        }
                        extra_out = match op2 {
                            b'p' => ih1,
                            b'a' => ihe4,
                            b'n' => ineut,
                            b'g' => 0,
                            _ => return out,
                        };
                    }
                }
                out.num_in = cnt;
                doing_inputs = false;
                if extra_out > 0 {
                    cnt += 1;
                    if !push(&mut out.iso_ids, cnt, extra_out) {
                        out.ierr = -2;
                        return out;
                    }
                }
            } else {
                return out;
            }
        } else {
            cnt += 1;
            if !push(&mut out.iso_ids, cnt, cid) {
                out.ierr = -2;
                return out;
            }
        }
        i = j + 2;
    }
    out.num_out = cnt - out.num_in;
    out.ierr = 0;
    out
}

fn super_fchar(s: &str, n: usize) -> String {
    let b = s.as_bytes();
    String::from_utf8_lossy(&b[..b.len().min(n)])
        .trim_end_matches(' ')
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_two_character_ops_and_plain_handles() {
        let nuc = NuclideCatalog::builtin_ref();
        let id =
            |s: &str| i32::try_from(nuc.get_nuclide_index(s).unwrap()).unwrap();
        let p = do_parse_reaction_handle("r_c12_pg_n13", nuc);
        assert_eq!(p.ierr, 0);
        assert_eq!((p.num_in, p.num_out), (2, 1));
        assert_eq!(
            p.iso_ids[..3],
            [Some(id("h1")), Some(id("c12")), Some(id("n13"))]
        );
        assert_eq!(p.op, "pg");
        let p = do_parse_reaction_handle("r_he4_he4_he4_to_c12", nuc);
        assert_eq!((p.ierr, p.num_in, p.num_out), (0, 3, 1));
        assert_eq!(p.op, "to");
        let p = do_parse_reaction_handle("r_n13_wk_c13", nuc);
        assert_eq!((p.ierr, p.num_in, p.num_out), (0, 1, 1));
        // `pg` after two inputs: cnt /= 2 (`reaclib_support.f90:305-309`).
        assert_eq!(do_parse_reaction_handle("r_h1_c12_pg_n13", nuc).ierr, -1);
        assert_eq!(do_parse_reaction_handle("x_c12_pg_n13", nuc).ierr, -1);
        // a non-nuclide after the op
        assert_eq!(do_parse_reaction_handle("r_c12_pg_xx", nuc).ierr, -1);
    }
}
