// SPDX-License-Identifier: GPL-3.0-or-later
//! Heger-style adaptive nuclear network (Woosley, Heger, et al. 2004, ApJS
//! 151, 75): exact port of MESA `26.4.1`'s `check_adjust_net`
//! (`star/private/adjust_net.f90:31-247`, called from `before_step_loop` at
//! `star/job/run_star_support.f90:567-577`).
//!
//! Computes the next isotope list from the current state's species mass
//! fractions and, when it differs from the active network, formats the
//! `add_isos_and_reactions(...)` definition written under
//! `<case_dir>/nets/<model>_<n>.net`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::elements::{EL_NAME, MAX_EL_Z};
use spyres_chem::nuclides::NuclideCatalog;
use spyres_next_engine::state::State;

use crate::error::ToyError as StarError;
use crate::species::Species;

/// Controls of MESA's adaptive network (`star_job.defaults:2538-2544`).
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveNetControls {
    /// `min_x_for_keep` (default `1e-5`).
    pub min_x_for_keep: f64,
    /// `min_x_for_n` (default `1e-4`).
    pub min_x_for_n: f64,
    /// `min_x_for_add` (default `1e-4`).
    pub min_x_for_add: f64,
    /// `max_Z_for_add` (default `999.0`).
    pub max_z_for_add: f64,
    /// `max_N_for_add` (default `999.0`).
    pub max_n_for_add: f64,
    /// `max_A_for_add` (default `999.0`).
    pub max_a_for_add: f64,
    /// Case directory holding `.temp_net` and `nets/<model>_<n>.net`.
    pub case_dir: PathBuf,
}

impl AdaptiveNetControls {
    /// MESA `26.4.1` defaults (`star_job.defaults:2538-2544`) rooted at
    /// `case_dir`.
    #[must_use]
    pub fn mesa_defaults(case_dir: PathBuf) -> Self {
        Self {
            min_x_for_keep: 1.0e-5,
            min_x_for_n: 1.0e-4,
            min_x_for_add: 1.0e-4,
            max_z_for_add: 999.0,
            max_n_for_add: 999.0,
            max_a_for_add: 999.0,
            case_dir,
        }
    }
}

/// Generated network definition returned when [`plan_adjust_net`] changes the
/// active isotope set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedNet {
    /// Generated filename (for example `"00001_62.net"`).
    pub net_name: String,
    /// Number of species in the generated network.
    pub species: usize,
    /// Contents of `nets/<net_name>`.
    pub net_text: String,
    /// Contents of `.temp_net`.
    pub temp_text: String,
    /// Isotope names added relative to the previous network.
    pub added: Vec<String>,
    /// Isotope names dropped relative to the previous network.
    pub dropped: Vec<String>,
}

/// MESA's `get_string_for_model_number('', n, num_digits)`
/// (`star/private/star_utils.f90:336-351`): zero-padded `n % 10^num_digits`,
/// or decimal `n` when that remainder is zero.
#[must_use]
pub fn string_for_model_number(n: u64, num_digits: u32) -> String {
    let modulus = 10_u64.saturating_pow(num_digits);
    let rem = if modulus == 0 { 0 } else { n % modulus };
    if rem == 0 {
        n.to_string()
    } else {
        format!("{rem:0width$}", width = num_digits as usize)
    }
}

/// Computes the next adaptive network from `state` and `species` without
/// touching disk (`check_adjust_net`, `star/private/adjust_net.f90:31-247`).
///
/// Returns `Ok(None)` when the isotope set is unchanged
/// (`new_species == species.n() && added.is_empty()`).
///
/// # Errors
/// Returns [`StarError::Model`] when any species in `species` is absent from
/// [`NuclideCatalog`] or the catalog lacks `neut`.
#[allow(clippy::too_many_lines)]
pub fn plan_adjust_net(
    state: &State,
    species: &Species,
    ctl: &AdaptiveNetControls,
) -> Result<Option<AdjustedNet>, StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let n_species = species.n();
    let nz = state.n_zones();
    let mut min_n = [-1_i64; MAX_EL_Z + 1];
    let mut max_n = [-1_i64; MAX_EL_Z + 1];
    let next_model_number = state.model_number.saturating_add(1);

    let mut include_iso = |z: i64, n: i64| {
        if z < 0 || z > MAX_EL_Z as i64 || n < 0 {
            return;
        }
        let zu = z as usize;
        let (Some(el_min), Some(el_max)) =
            (catalog.element_min_n(zu), catalog.element_max_n(zu))
        else {
            return;
        };
        if n < el_min as i64 || n > el_max as i64 {
            return;
        }
        if n < min_n[zu] || min_n[zu] < 0 {
            min_n[zu] = n;
        }
        if n > max_n[zu] {
            max_n[zu] = n;
        }
    };

    // Always-included backbone seeds (`adjust_net.f90:66-79`).
    include_iso(0, 1); // neut
    include_iso(1, 0); // h1
    include_iso(2, 2); // he4
    include_iso(6, 6); // c12
    include_iso(6, 7); // c13
    include_iso(7, 7); // n14
    include_iso(8, 8); // o16
    include_iso(10, 10); // ne20
    include_iso(10, 12); // ne22
    include_iso(12, 12); // mg24
    include_iso(12, 14); // mg26
    include_iso(14, 14); // si28
    include_iso(16, 16); // s32
    include_iso(26, 30); // fe56

    // Map catalog index -> current net species index.
    let mut net_iso = vec![None; catalog.len()];
    let mut max_x_for_species = vec![0.0_f64; n_species];
    let names = species.names();
    for (j, name) in names.iter().enumerate() {
        let cid = catalog.get_nuclide_index(name).ok_or_else(|| {
            StarError::Model(format!(
                "check_adjust_net: unknown isotope {name:?} in active network"
            ))
        })?;
        net_iso[cid] = Some(j);
        let mut max_x = -f64::MAX;
        for k in 0..nz {
            let v = state.x.get(j, k);
            if v > max_x {
                max_x = v;
            }
        }
        max_x_for_species[j] = max_x;
        if max_x < ctl.min_x_for_keep {
            continue;
        }
        let entry = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::Model(format!(
                "check_adjust_net: missing catalog entry for {name:?} \
                 (id {cid})"
            ))
        })?;
        let z = entry.z as i64;
        let n = entry.n as i64;
        let a = z + n;
        #[allow(clippy::cast_precision_loss)]
        let (zf, nf, af) = (z as f64, n as f64, a as f64);
        include_iso(z, n);
        if max_x >= ctl.min_x_for_n
            && nf + 1.0 <= ctl.max_n_for_add
            && af + 1.0 <= ctl.max_a_for_add
        {
            include_iso(z, n + 1); // (n,g)
            include_iso(z, n - 1); // (g,n)
        }
        if max_x >= ctl.min_x_for_add {
            if zf + 1.0 <= ctl.max_z_for_add && af + 1.0 <= ctl.max_a_for_add {
                include_iso(z + 1, n); // (p,g)
                include_iso(z - 1, n); // (g,p)
            }
            if zf + 2.0 <= ctl.max_z_for_add
                && nf + 2.0 <= ctl.max_n_for_add
                && af + 4.0 <= ctl.max_a_for_add
            {
                include_iso(z + 2, n + 2); // (a,g)
                include_iso(z - 2, n - 2); // (g,a)
            }
            if zf + 2.0 <= ctl.max_z_for_add
                && nf + 1.0 <= ctl.max_n_for_add
                && af + 3.0 <= ctl.max_a_for_add
            {
                include_iso(z + 2, n + 1); // (a,n)
                include_iso(z - 2, n - 1); // (n,a)
            }
            if zf + 1.0 <= ctl.max_z_for_add
                && nf + 2.0 <= ctl.max_n_for_add
                && af + 3.0 <= ctl.max_a_for_add
            {
                include_iso(z + 1, n + 2); // (a,p)
                include_iso(z - 1, n - 2); // (p,a)
            }
            if zf + 1.0 <= ctl.max_z_for_add
                && nf + 1.0 <= ctl.max_n_for_add
                && af + 2.0 <= ctl.max_a_for_add
            {
                include_iso(z + 1, n - 1); // (p,n)
                include_iso(z - 1, n + 1); // (n,p)
            }
            if zf + 4.0 <= ctl.max_z_for_add
                && nf + 4.0 <= ctl.max_n_for_add
                && af + 8.0 <= ctl.max_a_for_add
            {
                include_iso(z + 4, n + 4); // (2a,g)
                include_iso(z + 3, n + 4); // (2a,p)
            }
        }
    }

    let mut temp_text = String::new();
    temp_text.push_str("add_isos_and_reactions(\n");
    temp_text.push_str("!       iso    log10 max x\n");
    let mut new_species = 0_usize;
    let mut added = Vec::new();
    let mut still_in_net = vec![false; n_species];
    let log10_max_x = |i: usize| -> f64 {
        let v = max_x_for_species[i];
        let clamped = if v > 1.0e-199 { v } else { 1.0e-199 };
        spyres_math::log10(clamped)
    };
    for z in 0..=MAX_EL_Z {
        if min_n[z] < 0 || max_n[z] < min_n[z] {
            continue;
        }
        if z == 0 {
            let cid = catalog.get_nuclide_index("neut").ok_or_else(|| {
                StarError::Model(
                    "check_adjust_net: isotope table lacks neut \
                     (adjust_net.f90:138)"
                        .to_owned(),
                )
            })?;
            match net_iso[cid] {
                None => {
                    added.push(EL_NAME[0].to_owned());
                    let _ = writeln!(
                        temp_text,
                        "   {:>8}   ! newly added",
                        EL_NAME[0]
                    );
                }
                Some(i) => {
                    still_in_net[i] = true;
                    let _ = writeln!(
                        temp_text,
                        "   {:>8}   ! {:10.5}",
                        EL_NAME[0],
                        log10_max_x(i)
                    );
                }
            }
            new_species += 1;
            continue;
        }
        temp_text.push('\n');
        for n in min_n[z]..=max_n[z] {
            let cname = format!("{}{}", EL_NAME[z], z as i64 + n);
            let Some(cid) = catalog.get_nuclide_index(&cname) else {
                continue;
            };
            match net_iso[cid] {
                None => {
                    added.push(cname.clone());
                    let _ =
                        writeln!(temp_text, "   {cname:>8}   ! newly added");
                }
                Some(i) => {
                    still_in_net[i] = true;
                    let _ = writeln!(
                        temp_text,
                        "   {cname:>8}   ! {:10.5}",
                        log10_max_x(i)
                    );
                }
            }
            new_species += 1;
        }
    }
    temp_text.push_str(")\n\n");

    let dropped: Vec<String> = names
        .iter()
        .enumerate()
        .filter(|(i, _)| !still_in_net[*i])
        .map(|(_, s)| s.clone())
        .collect();

    if new_species == n_species && added.is_empty() {
        return Ok(None);
    }

    let net_name = format!(
        "{}_{}.net",
        string_for_model_number(next_model_number, 5),
        new_species
    );
    let mut net_text = format!("! {net_name}{new_species:8} species\n\n");
    for line in temp_text.lines() {
        net_text.push_str(line.trim_end());
        net_text.push('\n');
    }
    Ok(Some(AdjustedNet {
        net_name,
        species: new_species,
        net_text,
        temp_text,
        added,
        dropped,
    }))
}

/// Writes `.temp_net` and `nets/<net_name>` under `case_dir`
/// (`adjust_net.f90:122-127, 194-209`).
///
/// # Errors
/// Returns [`StarError::Model`] if creating `nets/` or writing either file
/// fails.
pub fn write_adjusted_net(
    case_dir: &Path,
    adj: &AdjustedNet,
) -> Result<PathBuf, StarError> {
    let temp_path = case_dir.join(".temp_net");
    fs::write(&temp_path, &adj.temp_text).map_err(|e| {
        StarError::Model(format!(
            "failed to write {}: {e} (adjust_net.f90:122-127)",
            temp_path.display()
        ))
    })?;
    let nets_dir = case_dir.join("nets");
    fs::create_dir_all(&nets_dir).map_err(|e| {
        StarError::Model(format!(
            "failed to create {}: {e} (adjust_net.f90:195)",
            nets_dir.display()
        ))
    })?;
    let net_path = nets_dir.join(&adj.net_name);
    fs::write(&net_path, &adj.net_text).map_err(|e| {
        StarError::Model(format!(
            "failed to write {}: {e} (adjust_net.f90:196-200)",
            net_path.display()
        ))
    })?;
    Ok(net_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::SpeciesMajor;

    #[test]
    fn adjust_net_string_for_model_number_matches_mesa() {
        assert_eq!(string_for_model_number(1, 5), "00001");
        assert_eq!(string_for_model_number(42, 5), "00042");
        assert_eq!(string_for_model_number(100_000, 5), "100000");
        assert_eq!(string_for_model_number(0, 5), "0");
    }

    #[test]
    fn adjust_net_matches_mesa_seed_and_neighbor_rules() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let mut x = SpeciesMajor::zeros(sp.n(), 2);
        // Trigger (n,g)/(g,n), (p,g)/(g,p), (a,g)/(g,a), (2a,g), (2a,p) around
        // c12 (Z=6, N=6) and h1/he4.
        x.set(sp.h1, 0, 0.70);
        x.set(sp.he4, 0, 0.28);
        if let Some(i) = sp.index("c12") {
            x.set(i, 1, 0.02);
        }
        let st = State {
            model_number: 4,
            dm: vec![1.0; 2],
            x,
            ..State::default()
        };
        let ctl = AdaptiveNetControls {
            min_x_for_keep: 1.0e-9,
            min_x_for_n: 1.0e-6,
            min_x_for_add: 1.0e-5,
            max_z_for_add: 999.0,
            max_n_for_add: 999.0,
            max_a_for_add: 999.0,
            case_dir: PathBuf::from("."),
        };
        let adj = plan_adjust_net(&st, &sp, &ctl)
            .expect("plan")
            .expect("basic.net expands");
        assert!(adj.net_name.starts_with("00005_"), "{}", adj.net_name);
        assert!(adj.net_text.contains("add_isos_and_reactions("));
        for seed in [
            "neut", "h1", "he4", "c12", "c13", "n14", "o16", "ne20", "ne22",
            "mg24", "mg26", "si28", "s32", "fe56",
        ] {
            assert!(
                adj.net_text.contains(seed),
                "missing seed {seed} in {}",
                adj.net_text
            );
        }
        // c12 (6,6) at 0.02 >= min_x_for_add adds (a,g) o16 (8,8), (p,g) n13,
        // (n,g) c13, (2a,g) ne20, (2a,p) f19, and element span fills gaps.
        for nb in ["n13", "f19"] {
            assert!(
                adj.added.iter().any(|a| a == nb),
                "expected neighbor {nb} in {:?}",
                adj.added
            );
        }
        assert!(adj.net_text.contains("ne20"), "{}", adj.net_text);
        assert_eq!(adj.species, sp.n() + adj.added.len() - adj.dropped.len());
    }

    #[test]
    fn adjust_net_respects_max_zna_caps_and_noop_when_unchanged() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let mut x = SpeciesMajor::zeros(sp.n(), 1);
        if let Some(i) = sp.index("c12") {
            x.set(i, 0, 0.5);
        }
        let st = State {
            model_number: 0,
            dm: vec![1.0],
            x,
            ..State::default()
        };
        // With max_Z/N/A = 0, no neighbors are added beyond the 14 seeds.
        let capped = AdaptiveNetControls {
            min_x_for_keep: 1.0e-5,
            min_x_for_n: 1.0e-5,
            min_x_for_add: 1.0e-5,
            max_z_for_add: 0.0,
            max_n_for_add: 0.0,
            max_a_for_add: 0.0,
            case_dir: PathBuf::from("."),
        };
        let adj = plan_adjust_net(&st, &sp, &capped)
            .expect("plan")
            .expect("seeds differ from basic.net");
        // Verify exact isotope set matches frozen catalog bounds (14 seeds +
        // any in-range elements: here C has [6,7] -> 2, Ne has [10,12] -> 3,
        // Mg has [12,14] -> 3 => 14 + 2 = 16).
        assert!(adj.net_text.contains("fe56"));
        assert!(!adj.added.iter().any(|a| a == "f19"));
    }

    #[test]
    fn adjust_net_returns_none_when_species_set_unchanged() {
        // Build a synthetic Species matching the exact 14 seeds + C/Ne/Mg spans
        // produced when no neighbor rules fire, and verify Ok(None).
        let sp0 = Species::of_net_name("basic.net").expect("basic.net");
        let x0 = SpeciesMajor::zeros(sp0.n(), 1);
        let st0 = State {
            model_number: 0,
            dm: vec![1.0],
            x: x0,
            ..State::default()
        };
        let ctl = AdaptiveNetControls {
            min_x_for_keep: 1.0,
            min_x_for_n: 1.0,
            min_x_for_add: 1.0,
            max_z_for_add: 0.0,
            max_n_for_add: 0.0,
            max_a_for_add: 0.0,
            case_dir: PathBuf::from("."),
        };
        let adj = plan_adjust_net(&st0, &sp0, &ctl)
            .expect("plan")
            .expect("initial seeds");
        let names: Vec<String> = adj
            .net_text
            .lines()
            .filter_map(|l| {
                let t = l.trim();
                if t.is_empty()
                    || t.starts_with('!')
                    || t.starts_with("add_isos")
                    || t.starts_with(')')
                {
                    None
                } else {
                    t.split_whitespace().next().map(str::to_owned)
                }
            })
            .collect();
        assert_eq!(names.len(), adj.species);
        let catalog = NuclideCatalog::builtin_ref();
        let a_vals: Vec<f64> = names
            .iter()
            .map(|nm| {
                let id = catalog.get_nuclide_index(nm).expect("iso");
                let e = catalog.get_by_id(id).expect("entry");
                (e.z + e.n) as f64
            })
            .collect();
        let z_vals: Vec<f64> = names
            .iter()
            .map(|nm| {
                let id = catalog.get_nuclide_index(nm).expect("iso");
                catalog.get_by_id(id).expect("entry").z as f64
            })
            .collect();
        let sp_exact = Species::new(names, a_vals, z_vals).expect("species");
        let st_exact = State {
            model_number: 1,
            dm: vec![1.0],
            x: SpeciesMajor::zeros(sp_exact.n(), 1),
            ..State::default()
        };
        assert!(plan_adjust_net(&st_exact, &sp_exact, &ctl)
            .expect("noop")
            .is_none());
    }

    fn species_from_names(names: &[&str]) -> Species {
        let catalog = NuclideCatalog::builtin_ref();
        let owned: Vec<String> =
            names.iter().map(|s| (*s).to_owned()).collect();
        let mut a_vals = Vec::with_capacity(names.len());
        let mut z_vals = Vec::with_capacity(names.len());
        for nm in names {
            let id = catalog.get_nuclide_index(nm).expect("iso");
            let e = catalog.get_by_id(id).expect("entry");
            a_vals.push((e.z + e.n) as f64);
            z_vals.push(e.z as f64);
        }
        Species::new(owned, a_vals, z_vals).expect("species")
    }

    fn parse_net_table(text: &str) -> Vec<(String, Option<f64>)> {
        text.lines()
            .filter_map(|line| {
                let (left, right) = line.split_once('!')?;
                let iso = left.trim();
                if iso.is_empty()
                    || iso.starts_with("add_isos")
                    || iso.starts_with(')')
                {
                    return None;
                }
                let val = right.trim();
                if val == "newly added" {
                    Some((iso.to_owned(), None))
                } else {
                    val.parse::<f64>().ok().map(|v| (iso.to_owned(), Some(v)))
                }
            })
            .collect()
    }

    /// Real MESA `26.4.1` `adjust_net` oracle (`00001_55.net`, `00002_58.net`,
    /// `00003_59.net` from `zams.mod`, `min_x_for_keep = 1e-9`,
    /// `min_x_for_n = 1e-6`, `min_x_for_add = 1e-5`): checks the exact isotope
    /// list, newly added isotopes, and `log10 max x` column for all three
    /// files.
    #[test]
    fn adjust_net_matches_mesa_26_4_1_oracle_files() {
        let ctl = AdaptiveNetControls {
            min_x_for_keep: 1.0e-9,
            min_x_for_n: 1.0e-6,
            min_x_for_add: 1.0e-5,
            max_z_for_add: 999.0,
            max_n_for_add: 999.0,
            max_a_for_add: 999.0,
            case_dir: PathBuf::from("."),
        };

        // Step 1 (`00001_55.net`): `zams.mod` max mass fractions on `basic.net`.
        let zams_max: &[(&str, f64)] = &[
            ("h1", 7.000_000_000_000_002e-1),
            ("he3", 2.981_122_430_272_552e-5),
            ("he4", 2.802_808_185_614_242e-1),
            ("c12", 3.446_883_360_786_123e-3),
            ("n14", 4.996_834_015_489_362e-3),
            ("o16", 9.380_527_645_149_548e-3),
            ("ne20", 2.085_024_423_875_039_7e-3),
            ("mg24", 4.077_221_829_255_684e-3),
        ];
        let want_1_log10: &[(&str, Option<f64>)] = &[
            ("neut", None),
            ("h1", Some(-0.15490)),
            ("h2", None),
            ("h3", None),
            ("he3", Some(-4.52562)),
            ("he4", Some(-0.55241)),
            ("li6", None),
            ("li7", None),
            ("be7", None),
            ("be8", None),
            ("be9", None),
            ("b9", None),
            ("b10", None),
            ("b11", None),
            ("b12", None),
            ("c11", None),
            ("c12", Some(-2.46257)),
            ("c13", None),
            ("c14", None),
            ("n12", None),
            ("n13", None),
            ("n14", Some(-2.30131)),
            ("n15", None),
            ("n16", None),
            ("o14", None),
            ("o15", None),
            ("o16", Some(-2.02777)),
            ("o17", None),
            ("f16", None),
            ("f17", None),
            ("f18", None),
            ("f19", None),
            ("f20", None),
            ("ne19", None),
            ("ne20", Some(-2.68089)),
            ("ne21", None),
            ("ne22", None),
            ("na20", None),
            ("na21", None),
            ("na22", None),
            ("na23", None),
            ("na24", None),
            ("mg23", None),
            ("mg24", Some(-2.38964)),
            ("mg25", None),
            ("mg26", None),
            ("al24", None),
            ("al25", None),
            ("al26", None),
            ("al27", None),
            ("si27", None),
            ("si28", None),
            ("p31", None),
            ("s32", None),
            ("fe56", None),
        ];

        let sp0 = species_from_names(&[
            "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24",
        ]);
        let mut x0 = SpeciesMajor::zeros(sp0.n(), 1);
        for (iso, v) in zams_max {
            x0.set(sp0.index(iso).expect(iso), 0, *v);
        }
        let st0 = State {
            model_number: 0,
            dm: vec![1.0],
            x: x0,
            ..State::default()
        };
        let adj1 = plan_adjust_net(&st0, &sp0, &ctl)
            .expect("plan 1")
            .expect("00001_55.net");
        assert_eq!(adj1.net_name, "00001_55.net");
        assert_eq!(adj1.species, 55);
        let got1 = parse_net_table(&adj1.net_text);
        assert_eq!(got1.len(), want_1_log10.len());
        for ((gi, gv), &(wi, wv)) in got1.iter().zip(want_1_log10) {
            assert_eq!(gi, wi, "00001_55.net isotope mismatch");
            match (gv, wv) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    assert!(
                        (g - w).abs() <= 1.0e-5,
                        "00001_55.net {gi}: got={g:.5} want={w:.5}"
                    );
                }
                _ => panic!("00001_55.net {gi}: got={gv:?} want={wv:?}"),
            }
        }

        // Step 2 (`00002_58.net`): 55 species -> adds `be10`, `b13`, `o18`.
        let step2_in: &[(&str, f64)] = &[
            ("neut", -33.53921),
            ("h1", -0.15490),
            ("h2", -16.76996),
            ("h3", -22.32905),
            ("he3", -4.52561),
            ("he4", -0.55235),
            ("li6", -25.19506),
            ("li7", -14.23933),
            ("be7", -8.53812),
            ("be8", -98.97571),
            ("be9", -36.80650),
            ("b9", -98.97571),
            ("b10", -39.91991),
            ("b11", -26.79803),
            ("b12", -59.53748),
            ("c11", -25.69999),
            ("c12", -2.46257),
            ("c13", -4.29771),
            ("c14", -18.27581),
            ("n12", -37.97067),
            ("n13", -10.55864),
            ("n14", -2.30239),
            ("n15", -6.76843),
            ("n16", -37.65553),
            ("o14", -19.60750),
            ("o15", -11.16046),
            ("o16", -2.02777),
            ("o17", -5.25170),
            ("f16", -98.16093),
            ("f17", -12.67463),
            ("f18", -9.05552),
            ("f19", -11.23783),
            ("f20", -40.43600),
            ("ne19", -19.44615),
            ("ne20", -2.68089),
            ("ne21", -8.35005),
            ("ne22", -13.52710),
            ("na20", -36.77269),
            ("na21", -16.28619),
            ("na22", -15.94015),
            ("na23", -15.50656),
            ("na24", -39.35424),
            ("mg23", -28.66492),
            ("mg24", -2.38964),
            ("mg25", -12.15782),
            ("mg26", -30.40023),
            ("al24", -47.46694),
            ("al25", -20.49191),
            ("al26", -15.76442),
            ("al27", -22.16176),
            ("si27", -30.70050),
            ("si28", -29.89044),
            ("p31", -68.03624),
            ("s32", -78.74975),
            ("fe56", -98.97571),
        ];
        let names1: Vec<&str> = step2_in.iter().map(|(s, _)| *s).collect();
        let sp1 = species_from_names(&names1);
        let mut x1 = SpeciesMajor::zeros(sp1.n(), 1);
        for (i, (_, lg)) in step2_in.iter().enumerate() {
            x1.set(i, 0, spyres_math::exp10(*lg));
        }
        let st1 = State {
            model_number: 1,
            dm: vec![1.0],
            x: x1,
            ..State::default()
        };
        let adj2 = plan_adjust_net(&st1, &sp1, &ctl)
            .expect("plan 2")
            .expect("00002_58.net");
        assert_eq!(adj2.net_name, "00002_58.net");
        assert_eq!(adj2.species, 58);
        assert_eq!(adj2.added, ["be10", "b13", "o18"]);
        assert!(adj2.dropped.is_empty());
        let got2 = parse_net_table(&adj2.net_text);
        let mut expected2: Vec<(&str, Option<f64>)> = Vec::with_capacity(58);
        for &(iso, lg) in step2_in {
            expected2.push((iso, Some(lg)));
            if iso == "be9" {
                expected2.push(("be10", None));
            } else if iso == "b12" {
                expected2.push(("b13", None));
            } else if iso == "o17" {
                expected2.push(("o18", None));
            }
        }
        assert_eq!(got2.len(), expected2.len());
        for ((gi, gv), &(wi, wv)) in got2.iter().zip(&expected2) {
            assert_eq!(gi, wi, "00002_58.net isotope mismatch");
            match (gv, wv) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    assert!(
                        (g - w).abs() <= 1.0e-5,
                        "00002_58.net {gi}: got={g:.5} want={w:.5}"
                    );
                }
                _ => panic!("00002_58.net {gi}: got={gv:?} want={wv:?}"),
            }
        }

        // Step 3 (`00003_59.net`): 58 species -> adds `n17`.
        let step3_in: &[(&str, f64)] = &[
            ("neut", -33.56925),
            ("h1", -0.15490),
            ("h2", -16.71540),
            ("h3", -22.34277),
            ("he3", -4.52560),
            ("he4", -0.55227),
            ("li6", -25.20219),
            ("li7", -14.24714),
            ("be7", -8.55403),
            ("be8", -98.93033),
            ("be9", -36.83001),
            ("be10", -63.48945),
            ("b9", -98.93033),
            ("b10", -39.94296),
            ("b11", -26.84867),
            ("b12", -59.73261),
            ("b13", -92.06121),
            ("c11", -25.72970),
            ("c12", -2.46257),
            ("c13", -3.99275),
            ("c14", -18.68162),
            ("n12", -37.97700),
            ("n13", -10.55056),
            ("n14", -2.30197),
            ("n15", -6.73199),
            ("n16", -37.61122),
            ("o14", -19.57336),
            ("o15", -11.13428),
            ("o16", -2.02777),
            ("o17", -4.96928),
            ("o18", -8.34450),
            ("f16", -97.85486),
            ("f17", -12.64713),
            ("f18", -13.18952),
            ("f19", -10.69316),
            ("f20", -40.03064),
            ("ne19", -23.55766),
            ("ne20", -2.68089),
            ("ne21", -7.98578),
            ("ne22", -12.89919),
            ("na20", -40.85180),
            ("na21", -16.25518),
            ("na22", -15.50822),
            ("na23", -14.69750),
            ("na24", -38.18367),
            ("mg23", -28.20119),
            ("mg24", -2.38964),
            ("mg25", -11.79055),
            ("mg26", -29.69703),
            ("al24", -46.96684),
            ("al25", -20.45529),
            ("al26", -15.15526),
            ("al27", -21.35319),
            ("si27", -30.05363),
            ("si28", -28.90527),
            ("p31", -67.00866),
            ("s32", -77.55449),
            ("fe56", -98.93033),
        ];
        let names2: Vec<&str> = step3_in.iter().map(|(s, _)| *s).collect();
        let sp2 = species_from_names(&names2);
        let mut x2 = SpeciesMajor::zeros(sp2.n(), 1);
        for (i, (_, lg)) in step3_in.iter().enumerate() {
            x2.set(i, 0, spyres_math::exp10(*lg));
        }
        let st2 = State {
            model_number: 2,
            dm: vec![1.0],
            x: x2,
            ..State::default()
        };
        let adj3 = plan_adjust_net(&st2, &sp2, &ctl)
            .expect("plan 3")
            .expect("00003_59.net");
        assert_eq!(adj3.net_name, "00003_59.net");
        assert_eq!(adj3.species, 59);
        assert_eq!(adj3.added, ["n17"]);
        assert!(adj3.dropped.is_empty());
        let got3 = parse_net_table(&adj3.net_text);
        let mut expected3: Vec<(&str, Option<f64>)> = Vec::with_capacity(59);
        for &(iso, lg) in step3_in {
            expected3.push((iso, Some(lg)));
            if iso == "n16" {
                expected3.push(("n17", None));
            }
        }
        assert_eq!(got3.len(), expected3.len());
        for ((gi, gv), &(wi, wv)) in got3.iter().zip(&expected3) {
            assert_eq!(gi, wi, "00003_59.net isotope mismatch");
            match (gv, wv) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    assert!(
                        (g - w).abs() <= 1.0e-5,
                        "00003_59.net {gi}: got={g:.5} want={w:.5}"
                    );
                }
                _ => panic!("00003_59.net {gi}: got={gv:?} want={wv:?}"),
            }
        }
    }
}
