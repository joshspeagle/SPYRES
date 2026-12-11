// SPDX-License-Identifier: GPL-3.0-or-later
//! `rates_initialize` (`rates/private/rates_initialize.f90`) on
//! [`RatesState`], with the `rates_lib` entry points that wrap it
//! (`rates/public/rates_lib.f90:34-188`).

use spyres_chem::NuclideCatalog;
use spyres_const::LN2;
use spyres_utils::{IntegerDict, Token, Tokenizer};

use super::{fchar, RatesInitError, RatesState, MAXLEN_REACTION_NAME};
use crate::rates_api::{MAX_NUM_REACTION_INPUTS, MAX_NUM_REACTION_OUTPUTS};
use crate::reaclib_input::{
    ICC, ICNO, IOO, IOTHER, IPHOTO, IPP, I_BURN_AR, I_BURN_C, I_BURN_CA,
    I_BURN_CR, I_BURN_FE, I_BURN_MG, I_BURN_N, I_BURN_NA, I_BURN_NE, I_BURN_O,
    I_BURN_S, I_BURN_SI, I_BURN_TI, NIN, NOUT,
};
use crate::reaclib_support::do_parse_reaction_handle;
use crate::types::ReaclibTerm;

/// `type rate_table_info` (`rates/public/rates_def.f90:833-840`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RateTableInfo {
    /// `use_rate_table`.
    pub use_rate_table: bool,
    /// `need_to_read`.
    pub need_to_read: bool,
    /// `rate_fname` (`character(len=132)`).
    pub rate_fname: String,
    /// `nT8s`.
    pub n_t8s: i32,
    /// `T8s(nT8s)`, unassociated until read.
    pub t8s: Option<Vec<f64>>,
    /// `f1(4*nT8s)`, unassociated until read.
    pub f1: Option<Vec<f64>>,
}

/// `is_pp_reaction` (`rates/private/rates_initialize.f90:462-475`).
#[must_use]
pub fn is_pp_reaction(reaction_handle: &str) -> bool {
    matches!(
        reaction_handle.trim_end_matches(' '),
        "r_h1_h1_wk_h2"
            | "r_h1_h1_ec_h2"
            | "r_h2_pg_he3"
            | "r_he3_he3_to_h1_h1_he4"
            | "r_he3_ag_be7"
            | "r_be7_wk_li7"
            | "r_h1_li7_to_he4_he4"
            | "r_li7_pa_he4"
            | "r_be7_pg_b8"
            | "r_b8_wk_he4_he4"
    )
}

/// `is_cno_reaction` (`rates/private/rates_initialize.f90:478-502`).
#[must_use]
pub fn is_cno_reaction(reaction_handle: &str) -> bool {
    matches!(
        reaction_handle.trim_end_matches(' '),
        "r_c12_pg_n13"
            | "r_c13_pg_n14"
            | "r_n13_wk_c13"
            | "r_n13_pg_o14"
            | "r_n14_pg_o15"
            | "r_n15_pg_o16"
            | "r_n15_pa_c12"
            | "r_o14_wk_n14"
            | "r_o14_ap_f17"
            | "r_o15_wk_n15"
            | "r_o16_pg_f17"
            | "r_o17_pg_f18"
            | "r_o17_pa_n14"
            | "r_o18_pg_f19"
            | "r_o18_pa_n15"
            | "r_f17_wk_o17"
            | "r_f17_pg_ne18"
            | "r_f18_pa_o15"
            | "r_f18_wk_o18"
            | "r_f19_pa_o16"
            | "r_ne18_wk_f18"
    )
}

/// The `setup` internal routine of `do_add_reaction_for_handle` and
/// `do_add_reaction_from_reaclib` (`rates_initialize.f90:119-138, 219-238`):
/// run-length packs `species(k+1 : k+num_particles)` into `reaction_io`.
///
/// `species(m)` is `None` where upstream reads an element it never set.
fn setup_io(
    reaction_io: &mut [i32],
    cnt: &mut [i32],
    species: &[Option<i32>],
    k: usize,
    num_particles: usize,
    what: &'static str,
) -> Result<usize, RatesInitError> {
    let oob = || {
        RatesInitError::new(
            what,
            "setup writes or reads outside its arrays (undefined upstream)",
        )
    };
    let sp = |m: usize| -> Result<i32, RatesInitError> {
        species.get(m - 1).copied().flatten().ok_or_else(|| {
            RatesInitError::new(
                what,
                format!(
                    "setup reads species({m}), never set (undefined upstream)"
                ),
            )
        })
    };
    *reaction_io.get_mut(0).ok_or_else(oob)? = 1;
    *reaction_io.get_mut(1).ok_or_else(oob)? = sp(k + 1)?;
    let mut num = 1usize;
    *cnt.get_mut(0).ok_or_else(oob)? = 1;
    for j in 2..=num_particles {
        if sp(k + j)? == sp(k + j - 1)? {
            *cnt.get_mut(num - 1).ok_or_else(oob)? += 1;
        } else {
            num += 1;
            *reaction_io.get_mut(2 * num - 1).ok_or_else(oob)? = sp(k + j)?;
            *cnt.get_mut(num - 1).ok_or_else(oob)? = 1;
        }
        let c = *cnt.get(num - 1).ok_or_else(oob)?;
        *reaction_io.get_mut(2 * num - 2).ok_or_else(oob)? = c;
    }
    Ok(num)
}

impl RatesState {
    /// `alloc_and_init_reaction_parameters`
    /// (`rates/private/rates_initialize.f90:1171-1207`).
    pub fn alloc_and_init_reaction_parameters(&mut self) {
        let n = self.rates_reaction_id_max;
        self.reaction_info = vec![String::new(); n];
        self.reaction_categories = vec![-1; n];
        self.reaction_is_reverse = vec![0; n];
        self.reaction_reaclib_lo = vec![0; n];
        self.reaction_reaclib_hi = vec![0; n];
        self.reverse_reaction_id = vec![0; n];
        self.reaction_screening_info = vec![[0; 3]; n];
        self.weak_reaction_info = vec![[0; 2]; n];
        self.reaction_ye_rho_exponents = vec![[0; 2]; n];
        self.reaction_inputs = vec![[0; 6]; n];
        self.reaction_outputs = vec![[0; 8]; n];
        self.std_reaction_qs = vec![-1e99; n];
        self.std_reaction_neu_qs = vec![-1e99; n];
        self.weak_low_t_rate = vec![-1e99; n];
        self.reaction_capacity = n;
    }

    /// `increase_num_reactions` (`rates/private/rates_initialize.f90:1133-1168`)
    /// with `grow_reactions_arrays` (`:1305-1366`).
    ///
    /// Growing reallocates to `2*rates_reaction_id_max + 1000` and sets the
    /// new entries of every array but `reaction_Name` to their defaults; the
    /// new `reaction_Name` entries are left unassigned. The defaults are what
    /// every entry past the old maximum holds afterwards, so each new entry
    /// is pushed with them here.
    pub fn increase_num_reactions(&mut self) {
        self.rates_reaction_id_max += 1;
        if self.rates_reaction_id_max > self.reaction_capacity {
            self.reaction_capacity = self.rates_reaction_id_max * 2 + 1000;
        }
        self.reaction_name.push(None);
        self.reaction_info.push(String::new());
        self.reaction_categories.push(-1);
        self.reaction_is_reverse.push(0);
        self.reaction_reaclib_lo.push(0);
        self.reaction_reaclib_hi.push(0);
        self.reverse_reaction_id.push(0);
        self.reaction_screening_info.push([0; 3]);
        self.weak_reaction_info.push([0; 2]);
        self.reaction_ye_rho_exponents.push([0; 2]);
        self.reaction_inputs.push([0; 6]);
        self.reaction_outputs.push([0; 8]);
        self.std_reaction_qs.push(-1e99);
        self.std_reaction_neu_qs.push(-1e99);
        self.weak_low_t_rate.push(-1e99);
        // `ri% nT8s = 0`, flags false, pointers nullified (`:1162-1167`).
        self.raw_rates_records.push(RateTableInfo::default());
    }

    /// `get_Qtotal(ir)` (`rates/private/rates_initialize.f90:1210-1239`).
    ///
    /// # Errors
    /// An id `reaction_Qtotal` cannot index (`chem_isos` outside its array).
    pub fn get_qtotal(
        &self,
        ir: usize,
        nuclides: &NuclideCatalog,
    ) -> Result<f64, RatesInitError> {
        let mut reactants: Vec<usize> = Vec::new();
        let bad = |id: i32| {
            RatesInitError::new(
                "get_Qtotal",
                format!("chem id {id} outside chem_isos (undefined upstream)"),
            )
        };
        let inp = &self.reaction_inputs[ir - 1];
        for k in (0..2 * MAX_NUM_REACTION_INPUTS).step_by(2) {
            let n = inp[k];
            if n == 0 {
                break;
            }
            let ii =
                usize::try_from(inp[k + 1]).map_err(|_| bad(inp[k + 1]))?;
            for _ in 0..n {
                reactants.push(ii);
            }
        }
        let num_in = reactants.len();
        let outp = &self.reaction_outputs[ir - 1];
        for k in (0..2 * MAX_NUM_REACTION_OUTPUTS).step_by(2) {
            let n = outp[k];
            if n == 0 {
                break;
            }
            let ii =
                usize::try_from(outp[k + 1]).map_err(|_| bad(outp[k + 1]))?;
            for _ in 0..n {
                reactants.push(ii);
            }
        }
        if reactants.len() > 100 {
            return Err(RatesInitError::new(
                "get_Qtotal",
                "more than 100 reactants: reactants(100) overflows (undefined upstream)",
            ));
        }
        let num_out = reactants.len() - num_in;
        nuclides
            .reaction_qtotal(num_in, num_out, &reactants)
            .map_err(|e| RatesInitError::new("get_Qtotal", e.to_string()))
    }

    /// `do_reaclib_indices_for_reaction` (`rates/private/reaclib_eval.f90:239-267`)
    /// on `reaclib_rates`: `None` where upstream sets `ierr = -1`.
    #[must_use]
    pub fn do_reaclib_indices_for_reaction(
        &self,
        handle: &str,
    ) -> Option<(usize, usize)> {
        let r = &self.reaclib_rates.as_ref()?.data;
        let lo0 = r
            .reaction_dict
            .as_ref()
            .and_then(|d| d.lookup(handle))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        if lo0 == 0 {
            return None;
        }
        let h = handle.trim_end_matches(' ');
        let n = r.len();
        let mut hi = n;
        for ir in lo0 + 1..=n {
            if r.reaction_handle[ir - 1] != h {
                hi = ir - 1;
                break;
            }
        }
        let mut lo = lo0;
        for ir in (1..lo0).rev() {
            if r.reaction_handle[ir - 1] != h {
                lo = ir + 1;
                break;
            }
        }
        Some((lo, hi))
    }

    /// The `reaclib_rates` entries `lo..=hi` as [`ReaclibTerm`]s.
    fn reaclib_terms(&self, lo: usize, hi: usize) -> Vec<ReaclibTerm> {
        let Some(x) = self.reaclib_rates.as_ref() else {
            return Vec::new();
        };
        (lo..=hi)
            .map(|i| {
                let k = i - 1;
                ReaclibTerm {
                    chapter: u8::try_from(x.data.chapter[k]).unwrap_or(0),
                    rflag: u8::try_from(u32::from(x.data.reaction_flag[k]))
                        .unwrap_or(b'?'),
                    inv_exp: i8::try_from(x.rev.inverse_exp[k]).unwrap_or(0),
                    coeffs: x.data.coefficients[k],
                    inv_c1: x.rev.inverse_coefficients[k][0],
                    inv_c2: x.rev.inverse_coefficients[k][1],
                    inv_part: x.rev.inverse_part[k],
                }
            })
            .collect()
    }

    /// `reaclib_rate_and_dlnT` (`rates/private/ratelib.f90:4191-4220`):
    /// `(lambda, dlambda_dlnT, rlambda, drlambda_dlnT)` for entries
    /// `lo..=hi` of `reaclib_rates`.
    #[must_use]
    pub fn reaclib_rate_and_dlnt(
        &self,
        lo: usize,
        hi: usize,
        t9: f64,
    ) -> (f64, f64, f64, f64) {
        let terms = self.reaclib_terms(lo, hi);
        crate::tfactors::eval_reaclib_terms_with_mode(
            &terms,
            t9,
            self.reaclib_min_t9,
            false,
            false,
        )
    }

    /// `set_weak_lowT_rate` (`rates/private/rates_initialize.f90:403-459`).
    ///
    /// # Errors
    /// An id outside `chem_isos`, or an unassigned `reaction_Name(ir)`.
    pub fn set_weak_low_t_rate(
        &mut self,
        ir: usize,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let x = ir - 1;
        if self.weak_reaction_info[x][0] == 0
            || self.weak_reaction_info[x][1] == 0
        {
            return Ok(());
        }
        let name = self.reaction_name_at(ir)?;
        let n1 = chem_name(nuclides, self.weak_reaction_info[x][0])?;
        let n2 = chem_name(nuclides, self.weak_reaction_info[x][1])?;
        let Some((lo, hi)) = self.do_reaclib_indices_for_reaction(&name) else {
            let i = self.do_get_weak_info_list_id(&n1, &n2);
            if i > 0 {
                let half_life = self.weak_info_list_halflife[i - 1];
                if half_life > 0.0 {
                    self.weak_low_t_rate[x] = LN2 / half_life;
                    return Ok(());
                }
            }
            self.weak_low_t_rate[x] = -1e-99;
            return Ok(());
        };
        // evaluate rates at T = 10^7 K (T9 = 0.01)
        let (mut lambda, _, _, _) = self.reaclib_rate_and_dlnt(lo, hi, 0.01);
        if let Some(r) = self.reaclib_rates.as_ref() {
            if lo <= r.data.num_from_weaklib && !r.data.also_in_reaclib[lo - 1]
            {
                lambda = -1.0;
            }
        }
        self.weak_low_t_rate[x] = lambda;
        let w = self.do_get_weak_rate_id(&n1, &n2);
        if w == 0 {
            return Ok(());
        }
        self.weak_reaclib_id[w - 1] = i32::try_from(ir).unwrap_or(i32::MAX);
        Ok(())
    }

    /// `alloc_reaction_ir` (`rates/private/rates_initialize.f90:242-269`):
    /// `(ir, already_defined)`.
    pub fn alloc_reaction_ir(
        &mut self,
        reaction_handle: &str,
    ) -> (usize, bool) {
        let ir = self.get_rates_reaction_id(reaction_handle);
        if ir > 0 {
            return (ir, true);
        }
        self.increase_num_reactions();
        (self.rates_reaction_id_max, false)
    }

    /// `set_reaction_info` (`rates/private/rates_initialize.f90:272-400`).
    ///
    /// # Errors
    /// `bad iso_in` / `bad iso_out` (upstream `mesa_error`), and ids upstream
    /// uses to index outside `chem_isos`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn set_reaction_info(
        &mut self,
        ir: usize,
        num_in: usize,
        num_out: usize,
        particles_in: usize,
        particles_out: usize,
        weak: bool,
        reaction_handle: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let x = ir - 1;
        let what = "set_reaction_info";
        self.reaction_name[x] =
            Some(fchar(reaction_handle, MAXLEN_REACTION_NAME));
        self.std_reaction_qs[x] = self.get_qtotal(ir, nuclides)?;
        self.std_reaction_neu_qs[x] = 0.0;
        self.weak_low_t_rate[x] = -1e99;

        let idx = |v: &[i32], k: usize| -> Result<i32, RatesInitError> {
            k.checked_sub(1)
                .and_then(|kk| v.get(kk).copied())
                .ok_or_else(|| {
                    RatesInitError::new(what, format!("index {k} outside the reaction array (undefined upstream)"))
                })
        };
        let iso_in = idx(&self.reaction_inputs[x], num_in * 2)?;
        let cin1 = idx(&self.reaction_inputs[x], num_in * 2 - 1)?;
        let iso_out = idx(&self.reaction_outputs[x], num_out * 2)?;
        let num_chem_isos = i32::try_from(nuclides.len()).unwrap_or(i32::MAX);
        if iso_in < 0 || iso_in > num_chem_isos {
            return Err(RatesInitError::new(
                what,
                format!("bad iso_in {iso_in} {num_in}: {reaction_handle}"),
            ));
        }
        if iso_out < 0 || iso_out > num_chem_isos {
            return Err(RatesInitError::new(
                what,
                format!("bad iso_out {iso_out}: {reaction_handle}"),
            ));
        }

        if weak {
            self.weak_reaction_info[x] = [iso_in, iso_out];
            let n1 = chem_name(nuclides, iso_in)?;
            let n2 = chem_name(nuclides, iso_out)?;
            let weak_j = self.do_get_weak_info_list_id(&n1, &n2);
            if weak_j > 0 {
                self.std_reaction_neu_qs[x] =
                    self.weak_info_list_qneu[weak_j - 1];
            }
            self.set_weak_low_t_rate(ir, nuclides)?;
        } else {
            self.weak_reaction_info[x] = [0, 0];
        }

        self.reaction_ye_rho_exponents[x][0] = 0;
        if particles_in > 1 {
            self.reaction_screening_info[x][0] = self.reaction_inputs[x][1];
            if cin1 > 1 {
                self.reaction_screening_info[x][1] =
                    self.reaction_screening_info[x][0];
            } else {
                self.reaction_screening_info[x][1] = self.reaction_inputs[x][3];
            }
            self.reaction_ye_rho_exponents[x][1] =
                i32::try_from(particles_in).unwrap_or(i32::MAX) - 1;
        } else {
            self.reaction_screening_info[x][0] = 0;
            self.reaction_screening_info[x][1] = 0;
            self.reaction_ye_rho_exponents[x][1] = 0;
        }
        self.reaction_screening_info[x][2] = 0;
        let mut cat = IOTHER;
        let ic12 = iso_id(nuclides, "c12");
        let io16 = iso_id(nuclides, "o16");
        if is_pp_reaction(reaction_handle) {
            cat = IPP;
        } else if is_cno_reaction(reaction_handle) {
            cat = ICNO;
        } else if num_in == 1 && cin1 == 2 {
            if iso_in == ic12 {
                cat = ICC;
            } else if iso_in == io16 {
                cat = IOO;
            }
        } else if num_in > 1 {
            let z = usize::try_from(iso_in)
                .ok()
                .and_then(|u| nuclides.get_by_id(u))
                .map(|e| e.z)
                .ok_or_else(|| RatesInitError::new(what, format!("chem_isos% Z({iso_in}) outside the array (undefined upstream)")))?;
            cat = match z {
                6 => I_BURN_C,
                7 => I_BURN_N,
                8 => I_BURN_O,
                10 => I_BURN_NE,
                11 => I_BURN_NA,
                12 => I_BURN_MG,
                14 => I_BURN_SI,
                16 => I_BURN_S,
                18 => I_BURN_AR,
                20 => I_BURN_CA,
                22 => I_BURN_TI,
                24 => I_BURN_CR,
                26 => I_BURN_FE,
                _ => cat,
            };
        } else if particles_in == 1 && particles_out == 2 && !weak {
            cat = IPHOTO;
        }
        self.reaction_categories[x] = cat;
        // `reaction_Info(ir) = reaction_handle` (`character(len=72)`).
        self.reaction_info[x] = fchar(reaction_handle, 72);
        self.reaction_names_dict
            .get_or_insert_with(IntegerDict::new)
            .define(reaction_handle, i64::try_from(ir).unwrap_or(i64::MAX));
        Ok(())
    }

    /// `do_add_reaction_for_handle` (`rates/private/rates_initialize.f90:65-139`),
    /// also `add_reaction_for_handle` (`rates/public/rates_lib.f90:183-188`).
    ///
    /// # Errors
    /// The handle does not parse (`ierr = -1`), and the errors of
    /// [`Self::set_reaction_info`].
    pub fn do_add_reaction_for_handle(
        &mut self,
        reaction_handle: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let p = do_parse_reaction_handle(reaction_handle, nuclides);
        if p.ierr != 0 {
            return Err(RatesInitError::new(
                "do_add_reaction_for_handle",
                format!(
                    "add_reaction_for_handle failed in reaclib_parse_handle {}",
                    reaction_handle.trim_end()
                ),
            ));
        }
        let (ir, already_defined) = self.alloc_reaction_ir(reaction_handle);
        if already_defined {
            return Ok(());
        }
        let x = ir - 1;
        self.reaction_inputs[x] = [0; 6];
        self.reaction_outputs[x] = [0; 8];
        let mut cin = [1_i32; MAX_NUM_REACTION_INPUTS];
        let mut cout = [1_i32; MAX_NUM_REACTION_OUTPUTS];
        let particles_in = p.num_in;
        let particles_out = p.num_out;
        let mut io = self.reaction_inputs[x];
        let num_in = setup_io(
            &mut io,
            &mut cin,
            &p.iso_ids,
            0,
            particles_in,
            "do_add_reaction_for_handle",
        )?;
        self.reaction_inputs[x] = io;
        let mut io = self.reaction_outputs[x];
        let num_out = setup_io(
            &mut io,
            &mut cout,
            &p.iso_ids,
            particles_in,
            particles_out,
            "do_add_reaction_for_handle",
        )?;
        self.reaction_outputs[x] = io;
        self.set_reaction_info(
            ir,
            num_in,
            num_out,
            particles_in,
            particles_out,
            false,
            reaction_handle,
            nuclides,
        )
    }

    /// `do_add_reaction_from_reaclib` (`rates/private/rates_initialize.f90:142-239`),
    /// also `add_reaction_from_reaclib` (`rates/public/rates_lib.f90:173-180`).
    ///
    /// `indx` is the 1-based index into `reaclib_rates`.
    ///
    /// # Errors
    /// `bad reverse_handle` / `bad reaction_handle` (`ierr = -1`), and the
    /// errors of [`Self::set_reaction_info`].
    pub fn do_add_reaction_from_reaclib(
        &mut self,
        reaction_handle: &str,
        reverse_handle: &str,
        indx: usize,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let what = "do_add_reaction_from_reaclib";
        let reverse = !reverse_handle.trim_end_matches(' ').is_empty();
        let r = &self
            .reaclib_rates
            .as_ref()
            .ok_or_else(|| {
                RatesInitError::new(
                    what,
                    "reaclib_rates is not set (undefined upstream)",
                )
            })?
            .data;
        let i = indx;
        let handle_i = r
            .reaction_handle
            .get(i.wrapping_sub(1))
            .ok_or_else(|| RatesInitError::new(what, format!("indx {indx} outside reaclib_rates (undefined upstream)")))?
            .clone();
        if reverse {
            if reverse_handle.trim_end_matches(' ') != handle_i {
                return Err(RatesInitError::new(what, format!(
                    "{} {handle_i}: bad reverse_handle for add_reaction_from_reaclib {indx}",
                    reverse_handle.trim_end()
                )));
            }
        } else if reaction_handle.trim_end_matches(' ') != handle_i {
            return Err(RatesInitError::new(what, format!(
                "{} {handle_i}: bad reaction_handle for add_reaction_from_reaclib {indx}",
                reaction_handle.trim_end()
            )));
        }
        let chapter = r.chapter[i - 1];
        let weak = r.reaction_flag[i - 1] == 'w';
        let ps: Vec<Option<i32>> =
            r.pspecies[i - 1].iter().map(|&v| Some(v)).collect();
        let cidx = usize::try_from(chapter - 1)
            .ok()
            .filter(|&c| c < NIN.len())
            .ok_or_else(|| {
                RatesInitError::new(
                    what,
                    format!(
                        "chapter {chapter} outside Nin (undefined upstream)"
                    ),
                )
            })?;

        let (ir, already_defined) = self.alloc_reaction_ir(reaction_handle);
        if already_defined {
            return Ok(());
        }
        let x = ir - 1;
        self.reaction_inputs[x] = [0; 6];
        self.reaction_outputs[x] = [0; 8];
        let mut cin = [1_i32; MAX_NUM_REACTION_INPUTS];
        let mut cout = [1_i32; MAX_NUM_REACTION_OUTPUTS];
        let (particles_in, particles_out, num_in, num_out);
        let mut io_in = self.reaction_inputs[x];
        let mut io_out = self.reaction_outputs[x];
        if reverse {
            particles_out = NIN[cidx];
            particles_in = NOUT[cidx];
            num_in = setup_io(
                &mut io_in,
                &mut cin,
                &ps,
                particles_out,
                particles_in,
                what,
            )?;
            num_out =
                setup_io(&mut io_out, &mut cout, &ps, 0, particles_out, what)?;
        } else {
            particles_in = NIN[cidx];
            particles_out = NOUT[cidx];
            num_in =
                setup_io(&mut io_in, &mut cin, &ps, 0, particles_in, what)?;
            num_out = setup_io(
                &mut io_out,
                &mut cout,
                &ps,
                particles_in,
                particles_out,
                what,
            )?;
        }
        self.reaction_inputs[x] = io_in;
        self.reaction_outputs[x] = io_out;
        self.set_reaction_info(
            ir,
            num_in,
            num_out,
            particles_in,
            particles_out,
            weak,
            reaction_handle,
            nuclides,
        )
    }

    /// `lookup_rate_name` (`rates/private/rates_initialize.f90:1292-1302`):
    /// `-1` if not found.
    ///
    /// # Errors
    /// An unassigned `reaction_Name` entry met before a match.
    pub fn lookup_rate_name(&self, s: &str) -> Result<i64, RatesInitError> {
        let t = s.trim_end_matches(' ');
        for i in 1..=self.rates_reaction_id_max {
            if self.reaction_name_at(i)? == t {
                return Ok(i64::try_from(i).unwrap_or(i64::MAX));
            }
        }
        Ok(-1)
    }

    /// `rate_from_file` (`rates/private/rates_initialize.f90:632-662`),
    /// also `read_rate_from_file` (`rates/public/rates_lib.f90:122-133`).
    ///
    /// # Errors
    /// `invalid rate file` (`ierr = -1`).
    pub fn rate_from_file(
        &mut self,
        rate_name: &str,
        filename: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        if rate_name.trim_end().is_empty() || filename.trim_end().is_empty() {
            return Ok(());
        }
        let mut ir = self.lookup_rate_name(rate_name)?;
        if ir <= 0 {
            let res = self.do_add_reaction_for_handle(rate_name, nuclides);
            if res.is_ok() {
                ir = self.lookup_rate_name(rate_name)?;
            }
            if res.is_err() || ir <= 0 {
                return Err(RatesInitError::new(
                    "rate_from_file",
                    format!("invalid rate file {}", rate_name.trim_end()),
                ));
            }
        }
        let ri =
            &mut self.raw_rates_records[usize::try_from(ir).unwrap_or(1) - 1];
        ri.use_rate_table = true;
        ri.need_to_read = true;
        ri.rate_fname = fchar(filename.trim_end(), 132);
        Ok(())
    }

    /// `read_rates_from_files` (`rates/public/rates_lib.f90:134-150`).
    ///
    /// # Errors
    /// The first failing [`Self::rate_from_file`].
    pub fn read_rates_from_files(
        &mut self,
        rate_names: &[&str],
        filenames: &[&str],
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        for (i, &name) in rate_names.iter().enumerate() {
            let fname = filenames.get(i).ok_or_else(|| {
                RatesInitError::new(
                    "read_rates_from_files",
                    "filenames(i) outside its array (undefined upstream)",
                )
            })?;
            self.rate_from_file(name, fname, nuclides)?;
        }
        Ok(())
    }

    /// `init_raw_rates_records` (`rates/private/rates_initialize.f90:519-629`),
    /// also `read_raw_rates_records` (`rates/public/rates_lib.f90:110-119`).
    ///
    /// # Errors
    /// `failed to open rates list file`, a malformed list (`ierr = -1`),
    /// and the last `rate_from_file` error (see below).
    pub fn init_raw_rates_records(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let fail = |m: String| RatesInitError::new("init_raw_rates_records", m);
        let mut dir = fchar(&self.rates_table_dir, 256);
        let mut filename = fchar(&format!("{dir}/rate_list.txt"), 256);
        let text = if let Some(t) = self.open_old(&filename) {
            t
        } else {
            dir = fchar(&format!("{}/rate_tables", self.rates_dir), 256);
            filename = fchar(&format!("{dir}/rate_list.txt"), 256);
            self.open_old(&filename).ok_or_else(|| {
                fail(format!("failed to open rates list file {filename}"))
            })?
        };
        self.rates_table_dir = fchar(&dir, 1000);
        let mut tok = Tokenizer::with_lengths(&text, 256, 256);
        // `ierr` as the loop leaves it: `rate_from_file` resets it to 0 on
        // every call, so only the last call's outcome survives; `error`
        // closes the unit and the next record read ends the loop
        // (`rates_initialize.f90:573-575, 624-627`).
        let mut last: Result<(), RatesInitError> = Ok(());
        loop {
            let rate_name = match tok.next_token() {
                Token::Eof => break,
                Token::Name(s) => s,
                other => {
                    return Err(fail(format!(
                        "expected a rate name, got {other:?}"
                    )));
                }
            };
            let Token::String(rate_fname) = tok.next_token() else {
                return Err(fail(format!(
                    "expected a quoted file name after '{rate_name}'"
                )));
            };
            last = self.rate_from_file(&rate_name, &rate_fname, nuclides);
            if last.is_err() {
                tok.close_unit();
            }
        }
        last
    }

    /// `do_rates_init` (`rates/private/rates_initialize.f90:1413-1420`):
    /// `mazurek_init`, whose coefficients are a pure function of its knots
    /// ([`crate::ratelib_unwired::weak_and_utils::mazurek_init`]).
    pub fn do_rates_init(&mut self) {
        let _ = crate::ratelib_unwired::weak_and_utils::mazurek_init();
    }

    /// `load_ecapture_data` (`rates/private/load_ecapture.f90:31-40`): the
    /// states list, then the transitions list.
    ///
    /// # Errors
    /// The errors of the two list readers.
    pub fn load_ecapture_data(&mut self) -> Result<(), RatesInitError> {
        if !self.do_ecapture {
            return Ok(());
        }
        let t = crate::loader::EcaptureTables::load_special_weak_files(
            self.path(&self.ecapture_states_file),
            self.path(&self.ecapture_transitions_file),
        )
        .map_err(|e| {
            RatesInitError::new("load_ecapture_data", e.to_string())
        })?;
        self.ecapture = Some(t);
        Ok(())
    }

    /// `init_rates_info` (`rates/private/rates_initialize.f90:1242-1269`).
    ///
    /// # Errors
    /// The first failing step.
    pub fn init_rates_info(
        &mut self,
        reactionlist_filename: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        self.init1_rates_info()?;
        self.start_rates_def_init()?;
        self.read_reaction_parameters(reactionlist_filename, nuclides)?;
        self.finish_rates_def_init(nuclides)?;
        self.do_rates_init();
        Ok(())
    }

    /// `read_reaction_parameters` (`rates/private/rates_initialize.f90:665-1131`):
    /// `reactionlist_filename` from the working directory, else from
    /// `<mesa_data_dir>/rates_data/`.
    ///
    /// # Errors
    /// `failed to open reaction_parameters file` and the errors of the
    /// line parser.
    pub fn read_reaction_parameters(
        &mut self,
        reactionlist_filename: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        self.alloc_and_init_reaction_parameters();
        let mut filename = fchar(reactionlist_filename.trim_end(), 256);
        let text = if let Some(t) = self.open_old(&filename) {
            t
        } else {
            filename = fchar(
                &format!(
                    "{}/rates_data/{}",
                    self.dirs.mesa_data_dir.trim_end(),
                    reactionlist_filename.trim_end()
                ),
                256,
            );
            self.open_old(&filename).ok_or_else(|| {
                RatesInitError::new(
                    "read_reaction_parameters",
                    format!(
                        "failed to open reaction_parameters file {}",
                        reactionlist_filename.trim_end()
                    ),
                )
            })?
        };
        crate::reaction_parameters::read_reaction_parameters_into(
            self, &text, nuclides,
        )
        .map_err(|e| {
            RatesInitError::new("read_reaction_parameters", e.to_string())
        })
    }

    /// `rates_init` (`rates/public/rates_lib.f90:34-96`).
    ///
    /// # Errors
    /// The first failing step.
    #[allow(clippy::too_many_arguments)]
    pub fn rates_init(
        &mut self,
        reactionlist_filename: &str,
        jina_reaclib_filename: &str,
        rates_table_dir_in: &str,
        use_suzuki_weak_rates: bool,
        use_special_weak_rates: bool,
        special_weak_states_file: &str,
        special_weak_transitions_file: &str,
        cache_dir: &str,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        self.rates_table_dir = fchar(rates_table_dir_in, 1000);
        self.set_rates_cache_dir(cache_dir)?;
        self.use_suzuki_tables = use_suzuki_weak_rates;
        self.weaklib_init();
        self.load_weak_data(nuclides)?;
        // map special weak rates controls to old names
        self.do_ecapture = use_special_weak_rates;
        self.ecapture_states_file = fchar(special_weak_states_file, 1000);
        self.ecapture_transitions_file =
            fchar(special_weak_transitions_file, 1000);
        self.ecapture = None; // `ecapture_init`
        if self.do_ecapture {
            self.load_ecapture_data()?;
        }
        self.reaclib_init(jina_reaclib_filename);
        self.do_read_reaclib()?;
        self.init_rates_info(reactionlist_filename, nuclides)?;
        self.have_finished_initialization = true;
        Ok(())
    }
}

/// `chem_isos% name(id)`.
fn chem_name(
    nuclides: &NuclideCatalog,
    id: i32,
) -> Result<String, RatesInitError> {
    usize::try_from(id)
        .ok()
        .and_then(|u| nuclides.get_by_id(u))
        .map(|e| e.name.clone())
        .ok_or_else(|| {
            RatesInitError::new(
                "chem_isos% name",
                format!("chem id {id} outside chem_isos (undefined upstream)"),
            )
        })
}

/// A `chem_def` isotope parameter (`ic12`, `io16`, ...) as its `chem_id`.
fn iso_id(nuclides: &NuclideCatalog, name: &str) -> i32 {
    nuclides
        .get_nuclide_index(name)
        .and_then(|v| i32::try_from(v).ok())
        .unwrap_or(-1)
}
