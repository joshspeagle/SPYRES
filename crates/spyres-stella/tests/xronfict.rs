// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for STELLA S1b (`xronfict`) helpers and byte-for-byte checks
//! against all 32 reference files in `mesa_stella/xronfict/` (`#172`).

use std::fs;
use std::path::PathBuf;

use spyres_stella::xronf_math::{
    bessi0, bessk0ex, calc_k_ff_wl, dasum, dcopy, dmach, gffcalc,
    hminus_absorp, icopy, igather, itablsrt, lnblnk, ndex, ndexd, ndexi, ndexs,
    scopy, sgthr, stblsort, tablsort, valence_nl,
};
use spyres_stella::{
    decode_fortran_record, decode_opacity_table, parse_lineatom_dat, pfsaha,
    read_linedata_dump, run_xronfict_all, sahaeqn, setnucms,
    write_linedata_dump, LineExpState, NUCMASS,
};

fn stella_bundle_root() -> Option<PathBuf> {
    let explicit = std::env::var("SPYRES_STELLA_BUNDLE").ok();
    let explicit = explicit.as_deref().map_or("", str::trim);
    if !explicit.is_empty() {
        let root = PathBuf::from(explicit);
        assert!(
            root.is_dir(),
            "SPYRES_STELLA_BUNDLE path `{}` is not a directory",
            root.display()
        );
        return Some(root);
    }
    let root = spyres_utils::resolve_spyres_data_dir().join("mesa_stella");
    if root.join("vladsf/lineatom.dat").is_file() {
        return Some(root);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_stella v3 bundle (with vladsf/) is missing (set \
         SPYRES_STELLA_BUNDLE, run `spyres data fetch --bundle mesa_stella`, \
         or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally); #172"
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): mesa_stella v3 bundle missing"
    );
    None
}

fn first_diff_info(got: &[u8], expected: &[u8]) -> String {
    let limit = got.len().min(expected.len());
    for i in 0..limit {
        if got[i] != expected[i] {
            return format!(
                "len got={} expected={}, first diff at byte {i}: got=0x{:02x} expected=0x{:02x}",
                got.len(),
                expected.len(),
                got[i],
                expected[i]
            );
        }
    }
    format!(
        "len mismatch: got={} expected={}",
        got.len(),
        expected.len()
    )
}

#[test]
fn xronfict_scalar_math_and_indexing_helpers() {
    assert!((bessi0(0.0) - 1.0).abs() < 1e-15);
    assert!(bessi0(5.0) > bessi0(2.0));
    assert!(bessk0ex(1.0) > 0.0 && bessk0ex(3.0) > 0.0);
    assert_eq!(dmach(1), f64::EPSILON);
    assert_eq!(dmach(2), f64::MIN_POSITIVE);
    assert_eq!(dmach(3), 1.0 / f64::MIN_POSITIVE);
    assert_eq!(lnblnk("abc   "), 3);
    assert_eq!(lnblnk("ab\0cd"), 2);
    assert_eq!(lnblnk("   "), 0);

    let inc = [1.0, 2.0, 4.0, 8.0];
    assert_eq!(ndex(2.0, &inc).unwrap(), 2);
    assert_eq!(ndexd(0.5, &inc).unwrap(), 0);
    assert_eq!(ndexd(2.0, &inc).unwrap(), 2);
    assert_eq!(ndexd(9.0, &inc).unwrap(), 4);
    let dec = [8.0, 4.0, 2.0, 1.0];
    assert_eq!(ndexd(9.0, &dec).unwrap(), 0);
    assert_eq!(ndexd(4.0, &dec).unwrap(), 2);
    assert_eq!(ndexd(1.0, &dec).unwrap(), 4);
    assert_eq!(ndexs(2.5_f32, &[1.0_f32, 2.0, 4.0]).unwrap(), 2);
    assert_eq!(ndexi(3, &[1, 3, 5]).unwrap(), 2);

    let mut idx = [0_i32; 4];
    tablsort(&[3.0, 1.0, 4.0, 2.0], &mut idx, 1);
    assert_eq!(idx, [2, 4, 1, 3]);
    tablsort(&[3.0, 1.0, 4.0, 2.0], &mut idx, -1);
    assert_eq!(idx, [3, 1, 4, 2]);
    stblsort(&[3.0_f32, 1.0, 2.0], &mut idx[..3], 1);
    assert_eq!(&idx[..3], &[2, 3, 1]);
    itablsrt(&[10, 0, 10, 0], &mut idx, 1);
    assert!(idx[0] == 2 || idx[0] == 4);
    assert!(idx[2] == 1 || idx[2] == 3);

    assert_eq!(valence_nl(1, 1).unwrap(), (1, 0));
    assert_eq!(valence_nl(6, 1).unwrap(), (2, 1));
    assert_eq!(valence_nl(26, 1).unwrap(), (3, 2));

    let mut nm = [0.0; 99];
    setnucms(&mut nm);
    assert_eq!(nm[83].to_bits(), nm[84].to_bits());
    assert_eq!(nm[93].to_bits(), nm[94].to_bits());
    assert_eq!(nm, NUCMASS);

    let mut gff = vec![0.0; 4];
    gffcalc(&mut gff, 1.0e4, &[1.0e14, 1.0e15], 2, 2, 2);
    assert!(gff.iter().all(|&v| v.is_finite() && v > 0.0));

    assert!(hminus_absorp(5000.0, 0.5, 4).unwrap() > 0.0);
    assert_eq!(hminus_absorp(5000.0, 2.0, 4).unwrap(), 0.0);

    assert_eq!(dasum(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0]), 28.0);
    let mut dy = [0.0; 3];
    dcopy(&[1.0, 2.0, 3.0], &mut dy, 3);
    assert_eq!(dy, [1.0, 2.0, 3.0]);
    let mut sy = [0.0_f32; 3];
    scopy(&[1.0_f32, 2.0, 3.0], &mut sy, 3);
    sgthr(3, &[10.0_f32, 20.0, 30.0], &mut sy, &[3, 1, 2]);
    assert_eq!(sy, [30.0, 10.0, 20.0]);
    let mut iy = [0_i32; 3];
    icopy(&[4, 5, 6], &mut iy, 3);
    igather(3, &mut iy, &[40, 50, 60], &[2, 3, 1]);
    assert_eq!(iy, [50, 60, 40]);
}

#[test]
fn hminus_absorp_matches_gfortran_ff_and_modes() {
    // Early returns matching gfortran -fno-automatic on hMinusAbsorp.f:35-43.
    assert_eq!(calc_k_ff_wl(5000.0, 0.182), 0.0);
    assert_eq!(calc_k_ff_wl(0.0, 0.5), 0.0);
    assert_eq!(calc_k_ff_wl(-100.0, 0.5), 0.0);
    assert_eq!(calc_k_ff_wl(12000.0, 0.5), 0.0); // t5040 = 0.42 < 0.5
    assert_eq!(calc_k_ff_wl(1400.0, 0.5), 0.0); // t5040 = 3.6 > r4(3.6)

    // Non-zero cases across both `s` (< 0.3645) and `g` (>= 0.3645) branches
    // generated by gfortran -O2 -ffixed-line-length-132 -w -fno-automatic
    // on hMinusAbsorp.f (`#2140`).
    let cases: &[(f64, f64, u64)] = &[
        (3000.0, 0.25, 0x3a4d_8df1_eff6_f230),
        (3000.0, 0.3644, 0x3a5b_bede_055a_7723),
        (3000.0, 0.3645, 0x3a5b_cf15_14fa_4b0e),
        (3000.0, 0.5, 0x3a68_88e4_2cc7_cf11),
        (3000.0, 1.0, 0x3a85_f371_eca2_a25f),
        (3000.0, 1.6419, 0x3a9c_56c4_236c_3cbd),
        (3000.0, 2.0, 0x3aa4_c959_c107_fc2a),
        (5000.0, 0.25, 0x3a46_e48e_4c22_0b69),
        (5000.0, 0.3644, 0x3a55_7ddb_79e6_0e70),
        (5000.0, 0.3645, 0x3a55_8a6a_dfcc_a2cd),
        (5000.0, 0.5, 0x3a63_0128_5116_03a7),
        (5000.0, 1.0, 0x3a81_00cd_ab2c_b570),
        (5000.0, 1.6419, 0x3a95_f384_8881_c075),
        (5000.0, 2.0, 0x3aa0_19e6_8404_625e),
        (10080.0, 0.25, 0x3a40_1f8f_b99a_cbf5),
        (10080.0, 0.3644, 0x3a4e_45dd_11a5_f161),
        (10080.0, 0.3645, 0x3a4e_578e_3f72_9504),
        (10080.0, 0.5, 0x3a5a_c503_a5eb_8c53),
        (10080.0, 1.0, 0x3a77_f351_32ad_e3e3),
        (10080.0, 1.6419, 0x3a8e_eb99_4d2e_c41e),
        (10080.0, 2.0, 0x3a96_ae11_cb3e_968c),
    ];
    for &(t, w, want_bits) in cases {
        let got_bits = calc_k_ff_wl(t, w).to_bits();
        assert_eq!(
            got_bits, want_bits,
            "calc_k_ff_wl({t}, {w}): got {got_bits:016x}, want {want_bits:016x}"
        );
    }

    let m1 = hminus_absorp(5000.0, 0.5, 1).unwrap();
    let m2 = hminus_absorp(5000.0, 0.5, 2).unwrap();
    let m3 = hminus_absorp(5000.0, 0.5, 3).unwrap();
    let m4 = hminus_absorp(5000.0, 0.5, 4).unwrap();
    let m5 = hminus_absorp(5000.0, 0.5, 5).unwrap();
    assert_eq!(m1.to_bits(), 0x3ab6_af84_65d5_e4a5);
    assert_eq!(m2.to_bits(), 0x3ab6_177b_234d_3488);
    assert_eq!(m3.to_bits(), 0x3a63_0128_5116_03a7);
    assert_eq!(m4.to_bits(), 0x3c80_dc0f_d1a9_1573);
    assert_eq!(m1.to_bits(), (m2 + m3).to_bits());
    assert_eq!(m3.to_bits(), calc_k_ff_wl(5000.0, 0.5).to_bits());
    assert_eq!(m5.to_bits(), f64::from(333.33_f32).to_bits());
}

#[test]
fn pfsaha_and_sahaeqn_smoke() {
    let mut ans = [0.0_f64; 6];
    pfsaha(1, 1, 3, 5000.0, 1.0e4, 1.0e12, &mut ans);
    assert!((ans[0] - 2.0).abs() < 1e-12);
    let mut frac = [0.0_f64; 7];
    let mut part = [0.0_f64; 7];
    let first =
        sahaeqn(1, true, 1.0e4, 1.0e4, 1.0e14, 1, 6, &mut frac, &mut part);
    assert_eq!(first, 1);
    assert!((frac[1] + frac[2] - 1.0).abs() < 1e-12);
    assert!(frac[0] > 0.0);
}

#[test]
fn lineexp_dump_roundtrip_and_plan_cache_match() {
    let sample = "\
         2
  500.0000 VVF    0.000 0.5      0.000 1.5   20000.000   1.00() 1s     () 2p    
  510.0000 VVF   -0.500 0.5     10.000 1.5   19617.000  26.00() 1s     () 2p    
";
    let parsed = parse_lineatom_dat(sample).expect("parse sample");
    assert_eq!(parsed.nlines0, 2);
    let bytes = write_linedata_dump(&parsed).expect("write dump");
    let decoded = read_linedata_dump(&bytes).expect("read dump");
    assert_eq!(parsed, decoded);

    let wlgrd = [6000.0, 5050.0, 4000.0];
    let dlnfreq = [0.2, 0.2];
    let mut iondenz = [[0.0_f64; 6]; 99];
    iondenz[0][0] = 1.0e10;
    iondenz[25][0] = 1.0e8;
    let ionstg1 = [1_i32; 99];

    let mut st_cached = LineExpState::default();
    st_cached.ensure_loaded(None, Some(&bytes)).unwrap();
    let mut op1 = [0.0; 2];
    let mut sc1 = [0.0; 2];
    st_cached
        .lineexpop_single(
            2, &dlnfreq, &wlgrd, &mut sc1, &mut op1, 1.0e4, 1.0e-5, &iondenz,
            &ionstg1,
        )
        .unwrap();
    let mut op2 = [0.0; 2];
    let mut sc2 = [0.0; 2];
    st_cached
        .lineexpop_single(
            2, &dlnfreq, &wlgrd, &mut sc2, &mut op2, 1.0e4, 1.0e-5, &iondenz,
            &ionstg1,
        )
        .unwrap();
    let mut st_fresh = LineExpState::default();
    st_fresh.ensure_loaded(None, Some(&bytes)).unwrap();
    let mut op3 = [0.0; 2];
    let mut sc3 = [0.0; 2];
    st_fresh
        .lineexpop_single(
            2, &dlnfreq, &wlgrd, &mut sc3, &mut op3, 1.0e4, 1.0e-5, &iondenz,
            &ionstg1,
        )
        .unwrap();
    for i in 0..2 {
        assert_eq!(op1[i].to_bits(), op2[i].to_bits());
        assert_eq!(op1[i].to_bits(), op3[i].to_bits());
        assert_eq!(sc1[i].to_bits(), sc3[i].to_bits());
    }

    // Zero-abundance elements keep `ionstg1[iz] == 0` (matching Fortran
    // `idenz(0:31*99*75)` at lineexpab_cor.f:29,72-73) without overflowing.
    let iondenz_zero = [[0.0_f64; 6]; 99];
    let ionstg_zero = [0_i32; 99];
    let mut op_z = [0.0; 2];
    let mut sc_z = [0.0; 2];
    st_fresh
        .lineexpop_single(
            2,
            &dlnfreq,
            &wlgrd,
            &mut sc_z,
            &mut op_z,
            1.0e4,
            1.0e-5,
            &iondenz_zero,
            &ionstg_zero,
        )
        .unwrap();
    assert_eq!(op_z, [0.0, 0.0]);

    // Empty line list returns cleanly without panicking.
    let mut st_empty = LineExpState::default();
    st_empty.ensure_loaded(Some("         0\n"), None).unwrap();
    let mut op0 = [0.0; 2];
    let mut sc0 = [0.0; 2];
    st_empty
        .lineexpop_single(
            2, &dlnfreq, &wlgrd, &mut sc0, &mut op0, 1.0e4, 1.0e-5, &iondenz,
            &ionstg1,
        )
        .unwrap();
    assert_eq!(op0, [0.0, 0.0]);
}

#[test]
fn xronfict_reproduces_all_32_mesa_stella_reference_outputs_byte_for_byte() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let mesa_mod =
        fs::read(root.join("eve2/mesa.mod")).expect("read eve2/mesa.mod");
    let mesa_xni =
        fs::read(root.join("eve2/mesa.xni")).expect("read eve2/mesa.xni");
    let lineatom_text = fs::read_to_string(root.join("vladsf/lineatom.dat"))
        .expect("read vladsf/lineatom.dat");
    let yakovlev_dir = root.join("vladsf/yakovlev");
    let ref_dir = root.join("xronfict");

    let all =
        run_xronfict_all(&mesa_mod, &mesa_xni, &lineatom_text, &yakovlev_dir)
            .expect("run_xronfict_all");

    let ref_dump = fs::read(ref_dir.join("linedata.dump")).expect("read dump");
    assert!(
        all.linedata_dump == ref_dump,
        "linedata.dump mismatch: {}",
        first_diff_info(&all.linedata_dump, &ref_dump)
    );

    for (idx, out) in all.tables.iter().enumerate() {
        let itable = idx + 1;
        let check_bytes = |name: &str, got: &[u8]| {
            let expected = fs::read(ref_dir.join(name))
                .unwrap_or_else(|e| panic!("read {name}: {e}"));
            assert!(
                got == expected.as_slice(),
                "{name} mismatch: {}",
                first_diff_info(got, &expected)
            );
        };
        check_bytes(&format!("lines{itable}.out"), out.lines_out.as_bytes());
        check_bytes(&format!("mesa_log.{itable}"), out.mesa_log.as_bytes());
        check_bytes(
            &format!("testabun{itable}.res"),
            out.testabun_res.as_bytes(),
        );
        check_bytes(
            &format!("ronfict{itable}.res"),
            out.ronfict_res.as_bytes(),
        );
        check_bytes(&format!("mesa.{itable}"), &out.mesa_table);

        // Decoded 0-ULP `.to_bits()` check on every `mesa.{itable}` field.
        let ref_bytes = fs::read(ref_dir.join(format!("mesa.{itable}")))
            .expect("read mesa");
        let got_rec =
            decode_opacity_table(&out.mesa_table).expect("decode got");
        let ref_rec = decode_opacity_table(&ref_bytes).expect("decode ref");
        assert_eq!(got_rec.nw, ref_rec.nw);
        assert_eq!(got_rec.stime.to_bits(), ref_rec.stime.to_bits());
        assert_eq!(got_rec.nfreq, ref_rec.nfreq);
        assert_eq!(got_rec.msta, ref_rec.msta);
        assert_eq!(got_rec.nrho, ref_rec.nrho);
        assert_eq!(got_rec.ntp, ref_rec.ntp);
        for (a, b) in got_rec.wavel.iter().zip(ref_rec.wavel.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got_rec.freq.iter().zip(ref_rec.freq.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got_rec.freqmn.iter().zip(ref_rec.freqmn.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got_rec.tptab.iter().zip(ref_rec.tptab.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got_rec.rhotab.iter().zip(ref_rec.rhotab.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got_rec.hpbansc1.iter().zip(ref_rec.hpbansc1.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        if itable == 6 {
            let ab = out.mesa_ab.as_ref().expect("itable 6 produces mesa.ab");
            check_bytes("mesa.ab", ab);
            let ref_ab =
                fs::read(ref_dir.join("mesa.ab")).expect("read mesa.ab");
            let got_pl = decode_fortran_record(ab).expect("decode got mesa.ab");
            let ref_pl =
                decode_fortran_record(&ref_ab).expect("decode ref mesa.ab");
            for (ga, ra) in got_pl
                .as_chunks::<4>()
                .0
                .iter()
                .zip(ref_pl.as_chunks::<4>().0.iter())
            {
                let gf = f32::from_le_bytes(*ga);
                let rf = f32::from_le_bytes(*ra);
                assert_eq!(gf.to_bits(), rf.to_bits());
            }
        } else {
            assert!(out.mesa_ab.is_none());
        }
    }
}
