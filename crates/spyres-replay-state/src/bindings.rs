// SPDX-License-Identifier: GPL-3.0-or-later
//! The SPYRES counterpart of each wrapped MESA routine (hand-written, one
//! entry per routine; the routine names follow the port manifest
//! `benchmarks/dashboard/port_manifest/star__solver.toml` `routine_map`).

use spyres_eos::EosEvalOutput;
use spyres_replay::record::{Record, Value};
use spyres_star::state::model::StarModel;

/// How cell `k` sits in the hydrated model.
#[derive(Debug, Clone, Copy)]
pub enum Cells {
    /// `nz = k`, cell `k` at index `k - 1`; other cells stay poisoned.
    UpToK,
    /// A one-cell model holding cell `k` at index 0, for a counterpart that
    /// only exists as a sweep over all cells.
    Single,
}

/// Rust call of one routine on a hydrated model (0-based `k`).
pub type Call = fn(&mut StarModel, usize, &Record) -> Result<(), String>;

/// One binding.
pub struct Binding {
    /// Model layout.
    pub cells: Cells,
    /// Rust call.
    pub call: Call,
}

fn vec_arg<'r>(r: &'r Record, name: &str) -> Result<&'r [f64], String> {
    match r.value(name) {
        Some(Value::Vec(v)) => Ok(v),
        other => Err(format!("{name}: expected a vector, found {other:?}")),
    }
}

/// `store_eos_for_cell(s, k, res, d_dlnd, d_dlnT, d_dxa, ierr)`: the
/// explicit EOS results come from the entry record; `d_dxa` is MESA's
/// `(num_eos_d_dxa_results, species)` array in column-major order.
fn store_eos(m: &mut StarModel, k: usize, r: &Record) -> Result<(), String> {
    let res = vec_arg(r, "arg_res")?;
    let dd = vec_arg(r, "arg_d_dlnd")?;
    let dt = vec_arg(r, "arg_d_dlnt")?;
    let dxa = vec_arg(r, "arg_d_dxa")?;
    let mut out = EosEvalOutput::zeros(dxa.len() / 2);
    out.res.copy_from_slice(res);
    out.d_dlnd.copy_from_slice(dd);
    out.d_dln_t.copy_from_slice(dt);
    for (j, pair) in dxa.as_chunks::<2>().0.iter().enumerate() {
        out.d_dxa[j] = *pair;
    }
    spyres_star::micro::micro::store_eos_for_cell(m, k, &out)
        .map_err(|e| e.to_string())
}

/// Binding of family `fam` (`DO_EOS_FOR_CELL`, ...).
#[must_use]
pub fn get(fam: &str) -> Option<Binding> {
    match fam {
        // routine_map: do_eos_for_cell -> star_lib.rs::star_do_eos_for_cell
        "DO_EOS_FOR_CELL" => Some(Binding {
            cells: Cells::UpToK,
            call: |m, k, _| {
                spyres_star::state::star_lib::star_do_eos_for_cell(m, k)
                    .map_err(|e| e.to_string())
            },
        }),
        // routine_map: store_eos_for_cell -> micro.rs::store_eos_for_cell
        "STORE_EOS_FOR_CELL" => Some(Binding {
            cells: Cells::UpToK,
            call: store_eos,
        }),
        // No per-cell counterpart: do1_neu_kap's neutrino half is the sweep
        // micro.rs::do_neu (do_neu_inner), run on a one-cell model.
        "DO_NEU_FOR_CELL" => Some(Binding {
            cells: Cells::Single,
            call: |m, _, _| {
                spyres_star::micro::micro::do_neu(m).map_err(|e| e.to_string())
            },
        }),
        _ => None,
    }
}
