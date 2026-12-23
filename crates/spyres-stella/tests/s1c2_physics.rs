#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (0-ULP `.to_bits()`) oracle tests for STELLA S1c-2 (`#172`):
//! `StradState`, all 13 S1c-2 physics/transport/Jacobian/photometry modules,
//! `-fno-automatic` carryover, upstream quirk reproduction, and explicit
//! `StellaError` returns on unsupported / out-of-bounds branches.

use spyres_math::crlibm::{exp_rn, log10_rn, pow_rn};
use spyres_stella::constants::{
    CG, CMS, CSIGM, MFREQ, MZON, NATOM, NFREQ, NVARS, NYDIM, PI, R_SOL,
};
use spyres_stella::cosetbgh::{coset, rescal};
use spyres_stella::eddi::feau;
use spyres_stella::error::StellaError;
use spyres_stella::gdepos6::gdepos;
use spyres_stella::hapsepnc::happa;
use spyres_stella::hcdfjrad::difjac;
use spyres_stella::hcdfnrad::difmat;
use spyres_stella::hcdhaph::dhaph;
use spyres_stella::nthnew::{nth, smooth};
use spyres_stella::obsubvri::ubvnew;
use spyres_stella::oparon::opacit as oparon_opacit;
use spyres_stella::strad_state::StradState;
use spyres_stella::traneq::traneq;
use spyres_stella::ubv::{fp, ubv};
use spyres_stella::volenpumnoint::volen;

const ORACLE_HEX: &str = include_str!(
    "../../../benchmarks/fortran_mesa/stella_s1c2_oracles/mesa_26_4_1_stella_s1c2.hex"
);

fn parse_hex(tok: &str) -> u64 {
    u64::from_str_radix(tok, 16).expect("valid Z16.16 hex")
}

fn oracle_lines() -> Vec<&'static str> {
    ORACLE_HEX
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .collect()
}

fn assert_bits(label: &str, got: f64, expected_hex: &str) {
    let want = parse_hex(expected_hex);
    let got_bits = got.to_bits();
    assert!(
        got_bits == want,
        "{label}: got 0x{got_bits:016X} ({got:.17e}), want 0x{want:016X} ({:.17e}), ulp_diff={}",
        f64::from_bits(want),
        got_bits.abs_diff(want),
    );
}

fn init_base(state: &mut StradState) {
    *state = StradState::default();
    let ulgcap = 0.0_f64;
    let ulgeps = 13.0_f64;
    let ulg_tp = log10_rn(1.0e5);
    let ulg_pl = log10_rn(1.0e-6);
    let ulg_tm = -(log10_rn(4.0 * PI * CG) + ulg_pl) / 2.0;
    let ulg_p = ulg_pl + 2.0 * (14.0 - ulg_tm);
    let ulg_v = 14.0 - ulg_tm;
    let ulg_e = 2.0 * (14.0 - ulg_tm);
    state.uv = pow_rn(10.0, ulg_v);
    state.utime = pow_rn(10.0, ulg_tm);
    state.ur = 1.0e14;
    state.up = pow_rn(10.0, ulg_p - 7.0);
    state.upi = 1.0 / state.up;
    state.ue = pow_rn(10.0, ulg_e - 13.0);
    state.uei = 1.0 / state.ue;
    state.ck1 = (8.0 / 3.0)
        * CSIGM
        * pow_rn(
            10.0,
            3.0 * ulg_tm + 4.0 * (ulg_tp - 14.0) - 2.0 * ulg_pl - ulgcap,
        );
    state.ck2 = pow_rn(10.0, ulgeps + 3.0 * ulg_tm - 28.0);
    state.cfr = 2.0 / (1.5 * pow_rn(10.0, ulg_pl + 14.0 + ulgcap));
    state.um = 4.0 * PI * pow_rn(10.0, ulg_pl + 42.0) / CMS;
    state.urm = state.ur / R_SOL;
    state.clight = 2.997_924_580_0e+10 / state.uv;
    state.ckrad = 1.0e-1;
    state.cflux = 1.0e10;
    state.ccl = 1500.0;
    state.clum = 1.0e12;
    state.clumf = 1.0e11;
    state.cimp = 1.0e-2;
    state.nzon = 8;
    state.nfrus = 40;
    state.ncnd = 2;
    state.krad = (state.nzon - state.ncnd) * state.nfrus;
    state.knadap = 4;
    state.scat = true;
    state.eos.rad_p = false;
    state.eos.lst = 1;
    state.eos.jurs = 1;
    state.eos.kentr = 0;
    state.rce = 1.0e-2;
    state.amini = 0.0;
    state.amout = 1.0;
    state.dmout = 1.0e-4;
    state.tau_tol = 1.2;
    state.fit_tau = 3.0;
    state.rvis = 0.1;
    state.uplim = 1.0;
    state.haplim = 0.1;
    state.aq = 2.0;
    state.nrt = 2.0;
    state.eps_uq = 1.0e-3;
    state.kmnick = 3;
    state.xni = 0.05;
    state.xmni = 0.05;
    state.nstep = 1;
    state.ndebug = 1_000_000;
    state.lfr_debug = 1;
    state.nperturb = 0;
    state.kbad = 0;
    state.badste = false;
    state.evalja = false;
    state.edtm = false;
    state.frst = false;
    state.t = 1.0;
    state.toldg = 0.0;
    state.tnewg = 0.0;
    state.tfeau = 0.5;
    state.trlx = 1.0;
    state.tdlog = 0.5;
    state.thaplog1 = 0.0;
    state.thaplog2 = 1.0;
    state.lsaved = 1;
    state.lubv_b = 12;

    for l in 1..=NFREQ {
        let f = 0.05 * exp_rn(((l - 1) as f64) * 0.08);
        state.freqmn[l - 1] = f;
        state.weight[l - 1] = 0.08 * f;
        state.dlognu[l - 1] = 1.0 / 0.08;
        state.freqob[l - 1] = f;
        state.hedd[l - 1] = 0.5;
        state.hedn[l - 1] = 0.5;
        state.hedo[l - 1] = 0.45;
        state.nthick[l - 1] = 4;
        state.nthnew[l - 1] = 0;
        state.flsave[StradState::flsave_idx(l, 1)] =
            1.0e-2 * (1.0 + 0.1 * (l as f64)) / f;
        state.dur[l - 1] = if l % 2 == 0 { 0.05 } else { -0.02 };
    }
    state.flsave[StradState::flsave_idx(NFREQ + 1, 1)] = 1.0e-3;
    for l in (NFREQ + 1)..=MFREQ {
        state.freqob[l - 1] =
            state.freqob[NFREQ - 1] * exp_rn(((l - NFREQ) as f64) * 0.12);
        state.weight[l - 1] = state.weight[NFREQ - 1];
    }

    for i in 0..14 {
        state.rho_tab[i] = -18.0 + (i as f64) * 1.2;
        state.tp_tab[i] = 6.0 + (i as f64) * 0.5;
    }
    let msta = MZON / (MZON / 50) + 1;
    for im0 in 1..=msta {
        for i in 1..=14 {
            for j in 1..=14 {
                for l in 1..=NFREQ {
                    for iis in 1..=2 {
                        let idx = StradState::op_index(l, j, i, im0, iis);
                        let va = (((l + 3 * j + 7 * i + 11 * im0 + 13 * iis)
                            % 50) as f32)
                            * 0.06_f32
                            - 2.0_f32;
                        let vs = (((l + 5 * j + 3 * i + 13 * im0 + 7 * iis)
                            % 50) as f32)
                            * 0.06_f32
                            - 1.5_f32;
                        state.hptabab[idx] = va;
                        state.hptabsc[idx] = vs;
                    }
                }
            }
        }
    }

    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    for k in 1..=nzon {
        let rk = 0.05 + (k as f64) * 0.12;
        let uk = 0.0005 * (k as f64);
        let tk = 0.8 - ((k - 1) as f64) * 0.06;
        state.ry[k - 1] = rk;
        state.uy[k - 1] = uk;
        state.ty[k - 1] = tk;
        state.dm[k - 1] = 0.125;
        state.am[k - 1] = (k as f64) * 0.125;
        let rprev = if k == 1 { state.rce } else { state.ry[k - 2] };
        state.rho[k - 1] =
            3.0 * state.dm[k - 1] / (rk * rk * rk - rprev * rprev * rprev);
        state.chem0[k - 1] = 0.5;
        state.rtphi[k] = 0.1;
        state.nreg[k - 1] = 1;
        state.xnifor[k - 1] = 0.05;
        state.fjgam[StradState::fjgam_idx(k, 1)] = 0.5;
        state.fjgam[StradState::fjgam_idx(k, 2)] = 0.6;
        state.yabun[StradState::yabun_idx(1, k)] = 0.70;
        state.yabun[StradState::yabun_idx(2, k)] = 0.075;
        for l in 1..=NFREQ {
            state.lthick[StradState::lthick_idx(l, k)] = k <= 4 && l <= 25;
            let k_idx = StradState::km_freq_idx(k, l);
            state.eddn[k_idx] = 0.33 + 0.01 * (k as f64);
            state.eddo[k_idx] = 0.35 + 0.005 * (k as f64);
            state.eddj[k_idx] = state.eddn[k_idx];
            state.fradj[k_idx] = 0.1;
            state.fradh[k_idx] = 0.05;
            state.dhaphr[k_idx] = 0.01 * (l as f64);
        }
        state.y[StradState::y_idx(k, 1)] = rk;
        state.y[StradState::y_idx(nzon + k, 1)] = uk;
        state.y[StradState::y_idx(2 * nzon + k, 1)] = tk;
    }
    state.rtphi[0] = 0.1;
    state.rtphi[nzon + 1] = 0.1;
    for l in 1..=NFREQ {
        for k in (ncnd + 1)..=nzon {
            let rj = NVARS * nzon - ncnd + (nzon - ncnd) * (l - 1) + k;
            state.y[StradState::y_idx(rj, 1)] = 0.2 + 0.01 * (k as f64);
            state.y[StradState::y_idx(rj + state.krad as usize, 1)] =
                0.02 * (k as f64);
        }
    }
    state.eos.yat = [0.0; NATOM];
    state.eos.yat[0] = 0.70;
    state.eos.yat[1] = 0.075;
}

fn setup_traneq_common(state: &mut StradState) {
    state.km = 3;
    state.ncnd = 2;
    state.nzon = 8;
    state.nfrus = 40;
    state.krad = (state.nzon - state.ncnd) * state.nfrus;
    state.r0 = 0.25;
    state.r1 = 0.38;
    state.r2 = 0.52;
    state.rs0 = state.r0 * state.r0;
    state.rs1 = state.r1 * state.r1;
    state.rs2 = state.r2 * state.r2;
    state.rc0 = state.rs0 * state.r0;
    state.rc1 = state.rs1 * state.r1;
    state.rc2 = state.rs2 * state.r2;
    state.rcinv1 = 3.0 / (state.rc1 - state.rc0);
    state.dm1 = 0.125;
    state.dm2 = 0.125;
    state.u0 = 0.01;
    state.u1 = 0.02;
    state.u2 = 0.03;
    state.udivr =
        (state.rs0 * state.u0 + state.rs1 * state.u1) / (state.rc0 + state.rc1);
    state.eos.tp = 0.6;
    state.tp0 = 0.66;
    state.eos.pl = 1.5e-2;
    state.flcore = 0.2;
    state.capcor = 0.4;
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    for l in 1..=NFREQ {
        state.hapl[l - 1] = 0.5 + 0.02 * (l as f64);
        state.haab[l - 1] = 0.3 + 0.01 * (l as f64);
        state.haph[l - 1] = 0.4 + 0.015 * (l as f64);
        state.dur[l - 1] = if l % 2 == 0 { 0.05 } else { -0.02 };
        state.blckd[l - 1] = 0.25;
        for k in (ncnd + 1)..=nzon {
            let idx = NVARS * nzon - ncnd + (nzon - ncnd) * (l - 1) + k - 1;
            state.fsave[idx] = 0.3 + 0.01 * (l as f64) + 0.02 * (k as f64);
            state.fsave[idx + state.krad as usize] =
                0.04 + 0.002 * (l as f64) + 0.003 * (k as f64);
        }
    }
}

fn setup_difmat_fsave(state: &mut StradState) {
    state.ncnd = 2;
    state.nzon = 8;
    state.nfrus = 40;
    state.krad = (state.nzon - state.ncnd) * state.nfrus;
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    for k in 0..nzon {
        state.fsave[k] = state.ry[k];
        state.fsave[nzon + k] = state.uy[k];
        state.fsave[2 * nzon + k] = state.ty[k];
    }
    for l in 1..=state.nfrus as usize {
        for k in (ncnd + 1)..=nzon {
            let idx = NVARS * nzon - ncnd + (nzon - ncnd) * (l - 1) + k - 1;
            state.fsave[idx] = 0.2 + 0.005 * (l as f64) + 0.01 * (k as f64);
            state.fsave[idx + state.krad as usize] =
                0.03 + 0.001 * (l as f64) + 0.002 * (k as f64);
        }
    }
}

#[test]
fn s1c2_all_13_modules_match_gfortran_oracle_zero_ulp() {
    let lines = oracle_lines();
    let mut pos = 0_usize;
    let next_line = |p: &mut usize| -> &'static str {
        let ln = lines[*p];
        *p += 1;
        ln
    };

    let mut state = StradState::default();
    init_base(&mut state);

    // 1. COSET
    let hnt = [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08];
    let coset_cases = [
        (1, 1, 5, 0),
        (1, 4, 5, 0),
        (1, 12, 12, 0),
        (2, 1, 5, 0),
        (2, 3, 5, 0),
        (2, 5, 5, 0),
        (3, 1, 5, 1),
        (3, 3, 5, 1),
        (3, 5, 5, 0),
    ];
    for (m, nq, mo, id) in coset_cases {
        let mut el = [0.0_f64; 13];
        let mut tq = [0.0_f64; 4];
        coset(&hnt, m, nq, &mut el, &mut tq, mo, id).expect("coset ok");
        let hdr = next_line(&mut pos);
        assert!(
            hdr.starts_with("COSET_"),
            "expected COSET header, got {hdr}"
        );
        for (i, &v) in el.iter().enumerate() {
            let toks: Vec<&str> =
                next_line(&mut pos).split_whitespace().collect();
            assert_eq!(toks[0], "EL");
            assert_bits(&format!("{hdr} EL[{i}]"), v, toks[2]);
        }
        for (i, &v) in tq.iter().enumerate() {
            let toks: Vec<&str> =
                next_line(&mut pos).split_whitespace().collect();
            assert_eq!(toks[0], "TQ");
            assert_bits(&format!("{hdr} TQ[{i}]"), v, toks[2]);
        }
    }

    // 2. RESCAL
    state.h = 0.1;
    state.hmin = 0.05;
    state.hmax = 0.5;
    state.n_eq = 6;
    for j in 1..=4 {
        for i in 1..=6 {
            state.y[StradState::y_idx(i, j)] = ((i * 10 + j) as f64) * 0.125;
        }
    }
    let mut rh = 0.1;
    let mut rc = 2.0;
    rescal(&mut state, NYDIM, &mut rh, 10.0, &mut rc, 4).expect("rescal clamp");
    let toks: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(toks[0], "RESCAL_CLAMP");
    assert_bits("RESCAL_CLAMP rh", rh, toks[1]);
    assert_bits("RESCAL_CLAMP h", state.h, toks[2]);
    assert_bits("RESCAL_CLAMP rc", rc, toks[3]);
    for j in 2..=4 {
        for i in 1..=6 {
            let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
            assert_eq!(t[0], "RESCAL_CLAMP_Y");
            assert_bits(
                &format!("RESCAL_CLAMP_Y({i},{j})"),
                state.y[StradState::y_idx(i, j)],
                t[3],
            );
        }
    }
    state.h = 0.1;
    rh = 1.5;
    rc = 2.0;
    rescal(&mut state, NYDIM, &mut rh, 10.0, &mut rc, 4).expect("rescal free");
    let toks: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(toks[0], "RESCAL_FREE");
    assert_bits("RESCAL_FREE rh", rh, toks[1]);
    assert_bits("RESCAL_FREE h", state.h, toks[2]);
    assert_bits("RESCAL_FREE rc", rc, toks[3]);
    for j in 2..=4 {
        for i in 1..=6 {
            let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
            assert_eq!(t[0], "RESCAL_FREE_Y");
            assert_bits(
                &format!("RESCAL_FREE_Y({i},{j})"),
                state.y[StradState::y_idx(i, j)],
                t[3],
            );
        }
    }

    // 3. UBV & FP
    state.tph = 10_000.0;
    state.rph = 5.0;
    ubv(&mut state);
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "UBV_HOT");
    assert_bits("UBV_HOT mbol", state.mbol, t[1]);
    assert_bits("UBV_HOT mu", state.mu, t[2]);
    assert_bits("UBV_HOT mb", state.mb, t[3]);
    assert_bits("UBV_HOT mv", state.mv, t[4]);
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "FP_HOT");
    assert_bits("FP_HOT", fp(state.tph, 0.5), t[1]);
    state.tph = 50.0;
    state.rph = 5.0;
    ubv(&mut state);
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "UBV_COLD");
    assert_bits("UBV_COLD mbol", state.mbol, t[1]);
    assert_bits("UBV_COLD mu", state.mu, t[2]);
    assert_bits("UBV_COLD mb", state.mb, t[3]);
    assert_bits("UBV_COLD mv", state.mv, t[4]);
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "FP_COLD");
    assert_bits("FP_COLD", fp(state.tph, 0.318_256_83), t[1]);

    // 4. ubvnew
    ubvnew(&mut state).expect("ubvnew ok");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "UBVNEW");
    assert_bits("UBVNEW mu", state.mu, t[1]);
    assert_bits("UBVNEW mb", state.mb, t[2]);
    assert_bits("UBVNEW mv", state.mv, t[3]);
    assert_bits("UBVNEW mr", state.mr, t[4]);
    assert_bits("UBVNEW mi", state.mi, t[5]);

    // 5. VOLEN (two calls verifying -fno-automatic persistence)
    init_base(&mut state);
    state.knadap = 5;
    state.t = 0.5;
    state.nreg[1] = 3;
    state.kmnick = 3;
    state.fjgam[StradState::fjgam_idx(2, 1)] = 0.7;
    state.fjgam[StradState::fjgam_idx(2, 2)] = 0.9;
    state.toldg = 0.2;
    state.tnewg = 0.4;
    let t_sec_tmp = state.t * state.utime;
    state.tbeght = t_sec_tmp * 0.5;
    state.tburst = t_sec_tmp;
    state.amht = (state.am[1] - state.amini) * state.um * 1.5;
    state.eburst = 2.5;
    volen(&mut state, 2).expect("volen 1");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "VOLEN_1");
    assert_eq!(state.kmcor, t[1].parse::<i32>().unwrap());
    assert_bits("VOLEN_1 eng", state.eos.eng, t[2]);
    assert_bits("VOLEN_1 engt", state.eos.engt, t[3]);
    assert_bits("VOLEN_1 engpl", state.eos.engpl, t[4]);

    state.knadap = -4;
    state.nreg[5] = 3;
    state.xnifor[5] = 0.12;
    state.fjgam[StradState::fjgam_idx(6, 2)] = 0.65;
    state.t = 0.4;
    state.tbeght = 0.0;
    state.tburst = state.t * state.utime * 2.0;
    state.amht =
        f64::midpoint(state.am[4] - state.amini, state.am[5] - state.amini)
            * state.um;
    state.eburst = 1.7;
    volen(&mut state, 6).expect("volen 2");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "VOLEN_2");
    assert_eq!(state.kmcor, t[1].parse::<i32>().unwrap());
    assert_bits("VOLEN_2 eng", state.eos.eng, t[2]);
    assert_bits("VOLEN_2 engt", state.eos.engt, t[3]);
    assert_bits("VOLEN_2 engpl", state.eos.engpl, t[4]);

    // 6. HAPPA
    init_base(&mut state);
    state.knadap = 5;
    state.scat = true;
    state.kmhap = 3;
    state.eos.tp = 0.008;
    state.eos.pl = 1.2e-2;
    happa(&mut state).expect("happa 5");
    for l in [1, 10, 20, 40] {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "HAPPA_5");
        assert_bits(&format!("HAPPA_5 happal[{l}]"), state.happal[l - 1], t[2]);
        assert_bits(&format!("HAPPA_5 hapabs[{l}]"), state.hapabs[l - 1], t[3]);
    }
    state.knadap = 6;
    state.scat = false;
    state.kmhap = 15;
    state.eos.tp = 0.05;
    state.eos.pl = 5.0e-3;
    happa(&mut state).expect("happa 6");
    for l in [1, 10, 20, 40] {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "HAPPA_6");
        assert_bits(&format!("HAPPA_6 happal[{l}]"), state.happal[l - 1], t[2]);
        assert_bits(&format!("HAPPA_6 hapabs[{l}]"), state.hapabs[l - 1], t[3]);
    }

    // 7. OPACIT (oparon)
    init_base(&mut state);
    state.knadap = 5;
    state.scat = true;
    state.kmhap = 3;
    state.eos.tp = 0.5;
    state.eos.pl = 1.0e-1;
    state.eos.xe = 0.5;
    state.eos.xet = 0.2;
    state.eos.xepl = -0.1;
    oparon_opacit(&mut state).expect("oparon ok");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "OPARON");
    assert_bits("OPARON cappa", state.eos.cappa, t[1]);
    assert_bits("OPARON capt", state.eos.capt, t[2]);
    assert_bits("OPARON cappl", state.eos.cappl, t[3]);
    assert_bits("OPARON happal[1]", state.happal[0], t[4]);
    assert_bits("OPARON happal[20]", state.happal[19], t[5]);
    assert_bits("OPARON happal[40]", state.happal[39], t[6]);

    // 8. Gdepos
    init_base(&mut state);
    for k in 1..=state.nzon as usize {
        state.rho[k - 1] = 1.0e-8 * (10.0 - (k as f64));
    }
    state.knadap = 5;
    state.t = 1.2;
    state.toldg = 0.0;
    state.tnewg = 0.0;
    state.kmnick = 3;
    gdepos(&mut state).expect("gdepos 1");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "GDEP_1_T");
    assert_bits("GDEP_1 toldg", state.toldg, t[1]);
    assert_bits("GDEP_1 tnewg", state.tnewg, t[2]);
    for k in 1..=8 {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "GDEP_1_FJ");
        assert_bits(
            &format!("GDEP_1 FJgam[{k},2]"),
            state.fjgam[StradState::fjgam_idx(k, 2)],
            t[2],
        );
    }
    for k in (0..=29).step_by(5) {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "GDEP_1_FC");
        assert_bits(
            &format!("GDEP_1 fcom[{k},1]"),
            state.fcom[StradState::ray_freq_idx(k, 1)],
            t[2],
        );
    }
    state.knadap = -5;
    state.t = 1.5;
    state.toldg = 1.0;
    state.tnewg = 1.2;
    gdepos(&mut state).expect("gdepos 2");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "GDEP_2_T");
    assert_bits("GDEP_2 toldg", state.toldg, t[1]);
    assert_bits("GDEP_2 tnewg", state.tnewg, t[2]);
    for k in 1..=8 {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "GDEP_2_FJ");
        assert_bits(
            &format!("GDEP_2 FJgam[{k},1]"),
            state.fjgam[StradState::fjgam_idx(k, 1)],
            t[2],
        );
        assert_bits(
            &format!("GDEP_2 FJgam[{k},2]"),
            state.fjgam[StradState::fjgam_idx(k, 2)],
            t[3],
        );
    }

    // 9. NTH & SMOOTH
    init_base(&mut state);
    nth(&mut state, 2).expect("nth ok");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "NTH_NEEDBR");
    assert_eq!(i32::from(state.needbr), t[1].parse::<i32>().unwrap());
    for l in [1, 10, 20, 40] {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "NTH_IDX");
        assert_eq!(state.nthick[l - 1], t[2].parse::<i32>().unwrap());
        assert_eq!(state.nthnew[l - 1], t[3].parse::<i32>().unwrap());
    }
    for k in 1..=8 {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "NTH_LT");
        assert_eq!(
            i32::from(state.lthick[StradState::lthick_idx(1, k)]),
            t[2].parse::<i32>().unwrap()
        );
    }
    let ys = [
        (3, 0.10),
        (4, 0.12),
        (5, 0.14),
        (6, 0.145),
        (7, 0.20),
        (8, 0.26),
    ];
    for (k, v) in ys {
        state.y[StradState::y_idx(k, 1)] = v;
    }
    state.dm[3] = 0.05;
    state.dm[4] = 0.05;
    state.dm[5] = 0.50;
    state.dm[6] = 0.05;
    state.dm[7] = 0.05;
    smooth(&mut state).expect("smooth ok");
    for k in 1..=8 {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "SMOOTH_Y");
        assert_bits(
            &format!("SMOOTH_Y[{k}]"),
            state.y[StradState::y_idx(k, 1)],
            t[2],
        );
    }

    // 10. TranEq
    init_base(&mut state);
    setup_traneq_common(&mut state);
    for (km, frst, tag, neg_case) in [
        (3, true, "TRANEQ_K3", false),
        (5, false, "TRANEQ_K5", false),
        (7, true, "TRANEQ_K7", false),
        (8, true, "TRANEQ_K8", false),
        (5, false, "TRANEQ_NEG", true),
    ] {
        if neg_case {
            state.ncnd = -1;
            state.floor[NVARS] = 1.0e-4;
            let nzon = state.nzon as usize;
            let base =
                (NVARS as i32 * state.nzon - state.ncnd + km) as usize - 1;
            state.fsave[base + state.krad as usize - 1] = -0.5;
            state.fsave[base + state.krad as usize] = 0.5;
            let _ = nzon;
        }
        state.km = km;
        state.frst = frst;
        traneq(&mut state).expect("traneq ok");
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], tag);
        assert_bits(&format!("{tag} totj"), state.totj, t[1]);
        assert_bits(&format!("{tag} totw"), state.totw, t[2]);
        assert_bits(&format!("{tag} totwpr"), state.totwpr, t[3]);
        assert_bits(&format!("{tag} heatra"), state.heatra, t[4]);
        for l in [1, 20, 40] {
            let tl: Vec<&str> =
                next_line(&mut pos).split_whitespace().collect();
            assert_bits(&format!("{tag} DFJ[{l}]"), state.dfj[l - 1], tl[2]);
            assert_bits(&format!("{tag} DFH[{l}]"), state.dfh[l - 1], tl[3]);
        }
    }

    // 11. Feau
    init_base(&mut state);
    for l in 1..=MFREQ {
        state.freqob[l - 1] = 1.5 * exp_rn(-((l - 1) as f64) * 0.08);
    }
    state.ncnd = 2;
    state.scat = true;
    state.nstep = 5;
    state.lubv_b = 12;
    feau(&mut state, 2, 1).expect("feau 1");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "FEAU_DLFR");
    assert_eq!(state.dlfr_max, t[1].parse::<i32>().unwrap());
    for l in [1, 12, 20, 40] {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "FEAU_1");
        let idx = StradState::km_freq_idx(5, l);
        assert_bits(&format!("FEAU_1 EddN[5,{l}]"), state.eddn[idx], t[2]);
        assert_bits(&format!("FEAU_1 HEdN[{l}]"), state.hedn[l - 1], t[3]);
        assert_bits(&format!("FEAU_1 FRADJ[5,{l}]"), state.fradj[idx], t[4]);
        assert_bits(&format!("FEAU_1 FRADH[5,{l}]"), state.fradh[idx], t[5]);
    }
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "FEAU_EDDH");
    assert_bits("FEAU_EDDH", state.eddh[7], t[1]);
    let obs_end = (state.nfrus + state.dlfr_max) as usize;
    for l in [1, 10, 20, obs_end] {
        let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
        assert_eq!(t[0], "FEAU_OBS");
        assert_bits(&format!("FEAU_OBS Hobs[{l}]"), state.hobs[l - 1], t[2]);
        assert_bits(&format!("FEAU_OBS wH[{l}]"), state.wh[l - 1], t[3]);
        assert_bits(&format!("FEAU_OBS cH[{l}]"), state.ch[l - 1], t[4]);
    }
    feau(&mut state, 6, 1).expect("feau tretL");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "FEAU_TRETL");
    assert_bits(
        "FEAU_TRETL EddN[7,1]",
        state.eddn[StradState::km_freq_idx(7, 1)],
        t[1],
    );
    assert_bits("FEAU_TRETL HEdN[1]", state.hedn[0], t[2]);
    assert_bits(
        "FEAU_TRETL FRADJ[8,40]",
        state.fradj[StradState::km_freq_idx(8, 40)],
        t[3],
    );

    // 12. DHAPH
    init_base(&mut state);
    setup_difmat_fsave(&mut state);
    dhaph(&mut state).expect("dhaph ok");
    for k in 3..=7 {
        for l in [1, 20, 40] {
            let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
            assert_eq!(t[0], "DHAPH");
            assert_bits(
                &format!("DHAPH[{k},{l}]"),
                state.dhaphr[StradState::km_freq_idx(k, l)],
                t.last().expect("hex token"),
            );
        }
    }

    // 13. DIFMAT + DIFJAC
    init_base(&mut state);
    setup_difmat_fsave(&mut state);
    state.evalja = true;
    state.edtm = true;
    state.knadap = 4;
    state.scat = true;
    state.t = 1.25;
    state.tfeau = 1.0;
    state.trlx = 0.5;
    state.hl = 0.02;
    difmat(&mut state).expect("difmat ok");
    let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
    assert_eq!(t[0], "DIFMAT_META");
    assert_eq!(state.nzmod, t[1].parse::<i32>().unwrap());
    assert_eq!(state.nfun, t[2].parse::<i32>().unwrap());
    assert_eq!(i32::from(state.badste), t[3].parse::<i32>().unwrap());

    let n_active = NVARS * (state.nzon as usize) - (state.ncnd as usize)
        + ((state.nzon - state.ncnd) as usize) * 2 * (state.nfrus as usize);
    for i in 1..=n_active {
        if i <= 30 || i % 17 == 0 {
            let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
            assert_eq!(t[0], "DIFMAT_F");
            assert_bits(
                &format!("DIFMAT_F[{i}]"),
                state.fsave[NYDIM + i - 1],
                t[2],
            );
        }
    }
    let nzmod = state.nzmod as usize;
    for i in 1..=nzmod {
        if i <= 80 || i % 31 == 0 || i > nzmod - 20 {
            let t: Vec<&str> = next_line(&mut pos).split_whitespace().collect();
            assert_eq!(t[0], "DIFJAC_A");
            assert_eq!(state.irs[i - 1], t[2].parse::<i32>().unwrap());
            assert_eq!(state.ics[i - 1], t[3].parse::<i32>().unwrap());
            assert_bits(&format!("DIFJAC_A[{i}]"), state.ajac[i - 1], t[4]);
        }
    }
    assert_eq!(pos, lines.len(), "all oracle hex lines must be consumed");
}

#[test]
fn s1c2_unsupported_and_out_of_bounds_errors_fail_explicitly() {
    let mut state = StradState::default();
    init_base(&mut state);

    state.knadap = 1;
    state.kmhap = 1;
    state.eos.tp = 0.5;
    state.eos.pl = 0.1;
    assert!(matches!(
        happa(&mut state),
        Err(StellaError::UpstreamStop {
            routine: "happa",
            code: 64,
            ..
        })
    ));

    state.knadap = 5;
    state.kmhap = 0;
    assert!(matches!(
        happa(&mut state),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "happa",
            ..
        })
    ));

    init_base(&mut state);
    state.knadap = 2;
    assert!(matches!(
        gdepos(&mut state),
        Err(StellaError::UpstreamStop {
            routine: "gdepos",
            code: 52,
            ..
        })
    ));

    // `eddi.rs` calls `happa` before `eddi.f:286-289`, so `KNadap = 3` stops
    // with `happa` code 64 first.
    init_base(&mut state);
    state.knadap = 3;
    assert!(matches!(
        feau(&mut state, 2, 1),
        Err(StellaError::UpstreamStop {
            routine: "happa",
            code: 64,
            ..
        })
    ));

    init_base(&mut state);
    setup_difmat_fsave(&mut state);
    state.ndebug = 1;
    state.nstep = 5;
    assert!(matches!(
        difmat(&mut state),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "difmat",
            index: 56,
            ..
        })
    ));

    init_base(&mut state);
    assert!(matches!(
        volen(&mut state, 0),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "volen",
            ..
        })
    ));
    state.am = vec![0.0; MZON];
    state.amout = 1.0;
    state.volen_state.ivol = 0;
    assert!(matches!(
        volen(&mut state, 1),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "volen",
            ..
        })
    ));

    let hnt = [0.1; 7];
    let mut el = [0.0; 13];
    let mut tq = [0.0; 4];
    assert!(matches!(
        coset(&hnt, 3, 6, &mut el, &mut tq, 5, 0),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "coset",
            ..
        })
    ));

    init_base(&mut state);
    state.lsaved = 0;
    assert!(matches!(
        ubvnew(&mut state),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "ubvnew",
            ..
        })
    ));

    let mut rh = 1.0;
    let mut rc = 1.0;
    state.h = 0.1;
    state.hmin = 0.01;
    state.hmax = 1.0;
    state.n_eq = (NYDIM + 1) as i32;
    assert!(matches!(
        rescal(&mut state, NYDIM, &mut rh, 10.0, &mut rc, 4),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "rescal",
            ..
        })
    ));

    init_base(&mut state);
    setup_traneq_common(&mut state);
    state.km = 0;
    assert!(matches!(
        difjac(&mut state),
        Err(StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            ..
        })
    ));
}
