// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone CLI binary emitting Markdown tables for Safe Rust Wave 1 to
//! Wave 5 four-stage benchmarks (`spyres-bench`).
//!
//! Separated from unit/integration tests under `#146` so benchmark runners do
//! not live behind `#[ignore]` test functions.

#![forbid(unsafe_code)]

use std::fmt::Display;

use spyres_bench::{
    bench_chem_comp, bench_colors_sed, bench_eos_4d, bench_ion_4d,
    bench_kap_fixed, bench_net_eval, bench_rates_screen,
    run_all_eos_benchmarks, run_all_micro_solver_benchmarks,
    run_all_pulse_binary_astero_benchmarks, run_all_star_benchmarks,
    try_bench_atm_table, try_bench_ion_fe56, BenchRecord,
};

enum BenchRow {
    Ok(BenchRecord),
    UndefinedUpstream {
        workload: &'static str,
        n_zones: usize,
    },
}

fn try_row<E: Display>(
    workload: &'static str,
    n_zones: usize,
    res: Result<BenchRecord, E>,
) -> BenchRow {
    match res {
        Ok(rec) => BenchRow::Ok(rec),
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("interp_evbicub_db passes the unset locals i, j"),
                "{workload} (N={n_zones}) unexpected error: {msg}"
            );
            BenchRow::UndefinedUpstream { workload, n_zones }
        }
    }
}

fn print_bench_rows(wave_label: &str, rows: &[BenchRow]) {
    println!("## {wave_label}");
    println!();
    println!(
        "| Workload | N_zones | Stage 0 (us) | Stage 1 (us) | \
         Stage 2 (us) | Stage 3 (us) | Max Rel Err | Checksum |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for row in rows {
        match row {
            BenchRow::Ok(rec) => println!(
                "| `{}` | {} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | \
                 {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.3e} | {:.8e} |",
                rec.workload,
                rec.n_zones,
                rec.stage0.median_us,
                rec.stage0.iqr_us,
                rec.stage1.median_us,
                rec.stage1.iqr_us,
                rec.stage2.median_us,
                rec.stage2.iqr_us,
                rec.stage3.median_us,
                rec.stage3.iqr_us,
                rec.max_rel_err,
                rec.checksum
            ),
            BenchRow::UndefinedUpstream { workload, n_zones } => println!(
                "| `{workload}` | {n_zones} | N/A | N/A | N/A | N/A | N/A | \
                 explicit error (#1410 interior knot) |"
            ),
        }
    }
    println!();
}

fn print_bench_table(wave_label: &str, records: &[BenchRecord]) {
    let rows: Vec<BenchRow> =
        records.iter().cloned().map(BenchRow::Ok).collect();
    print_bench_rows(wave_label, &rows);
}

fn chem_colors_rows(
    zone_counts: &[usize],
    n_warmup: usize,
    n_repeats: usize,
) -> Vec<BenchRow> {
    let mut rows = Vec::with_capacity(zone_counts.len() * 4);
    for &nz in zone_counts {
        rows.push(BenchRow::Ok(bench_chem_comp(nz, n_warmup, n_repeats)));
        rows.push(try_row(
            "ion_fe56",
            nz,
            try_bench_ion_fe56(nz, n_warmup, n_repeats),
        ));
        rows.push(BenchRow::Ok(bench_ion_4d(nz, n_warmup, n_repeats)));
        rows.push(BenchRow::Ok(bench_colors_sed(nz, n_warmup, n_repeats)));
    }
    rows
}

fn kap_net_atm_rows(
    zone_counts: &[usize],
    n_warmup: usize,
    n_repeats: usize,
) -> Vec<BenchRow> {
    let mut rows = Vec::with_capacity(zone_counts.len() * 5);
    for &nz in zone_counts {
        rows.push(BenchRow::Ok(bench_eos_4d(nz, n_warmup, n_repeats)));
        rows.push(BenchRow::Ok(bench_kap_fixed(nz, n_warmup, n_repeats)));
        rows.push(BenchRow::Ok(bench_rates_screen(nz, n_warmup, n_repeats)));
        rows.push(BenchRow::Ok(bench_net_eval(nz, n_warmup, n_repeats)));
        rows.push(try_row(
            "atm_table",
            nz,
            try_bench_atm_table(nz, n_warmup, n_repeats),
        ));
    }
    rows
}

fn main() {
    let quick = std::env::args().any(|arg| arg == "--quick");
    if quick {
        print_bench_table(
            "Micro & Solver",
            &run_all_micro_solver_benchmarks(&[8], 1, 2),
        );
        print_bench_rows(
            "Chem, Ionization & Colors",
            &chem_colors_rows(&[8], 1, 2),
        );
        print_bench_table("EOS", &run_all_eos_benchmarks(&[8], 1, 2));
        print_bench_rows(
            "Kap, Rates, Net & Atm",
            &kap_net_atm_rows(&[8], 1, 2),
        );
        print_bench_table("1D Star", &run_all_star_benchmarks(&[8], 1, 2));
        print_bench_table(
            "Pulse, Binary & Astero",
            &run_all_pulse_binary_astero_benchmarks(&[8], 1, 2),
        );
        return;
    }

    print_bench_table(
        "Micro & Solver",
        &run_all_micro_solver_benchmarks(&[128, 1024, 4096], 3, 9),
    );
    print_bench_rows(
        "Chem, Ionization & Colors",
        &chem_colors_rows(&[128, 1024, 4096], 3, 9),
    );
    print_bench_table("EOS", &run_all_eos_benchmarks(&[128, 1024, 4096], 3, 9));
    print_bench_rows(
        "Kap, Rates, Net & Atm",
        &kap_net_atm_rows(&[128, 1024, 4096], 3, 9),
    );
    print_bench_table(
        "1D Star",
        &run_all_star_benchmarks(&[128, 512, 1024], 2, 7),
    );
    print_bench_table(
        "Pulse, Binary & Astero",
        &run_all_pulse_binary_astero_benchmarks(&[128, 512, 1024], 3, 11),
    );
}
