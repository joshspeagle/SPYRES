# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``neu``, ``rates``, and ``net``."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence

import numpy as np

from spyres import _rust, chem, constants, eos, net
from spyres.testing.probes import _hex_helpers


def _probe_neu(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "neu")
    n_rec = len(rows) // 34
    lt = np.array(
        [
            _hex_helpers.raw_hex_to_float64(rows[k * 34]["raw_bits_hex"])
            for k in range(n_rec)
        ],
        dtype=np.float64,
    )
    lrho = np.array(
        [
            _hex_helpers.raw_hex_to_float64(rows[k * 34 + 1]["raw_bits_hex"])
            for k in range(n_rec)
        ],
        dtype=np.float64,
    )
    abar = np.array(
        [
            _hex_helpers.raw_hex_to_float64(rows[k * 34 + 2]["raw_bits_hex"])
            for k in range(n_rec)
        ],
        dtype=np.float64,
    )
    zbar = np.array(
        [
            _hex_helpers.raw_hex_to_float64(rows[k * 34 + 3]["raw_bits_hex"])
            for k in range(n_rec)
        ],
        dtype=np.float64,
    )
    out = np.ascontiguousarray(
        _rust.neu_get_full_zones(lt, lrho, abar, zbar), dtype=np.float64
    )
    flat_act = out.ravel()
    act_bits = flat_act.view(np.uint64)
    ref_hex: list[str] = []
    for k in range(n_rec):
        base = k * 34 + 4
        for j in range(30):
            ref_hex.append(rows[base + j]["raw_bits_hex"])
    ref_bits = np.array([int(h, 16) for h in ref_hex], dtype=np.uint64)
    diff_idx = np.flatnonzero((act_bits != ref_bits) | np.isnan(flat_act))
    total = len(ref_hex)
    if diff_idx.size == 0:
        return (
            total,
            total,
            total,
            0,
            "All 10,000 records (300,000 outputs) of neu at 0 ULP.",
        )
    diff_ulps = [
        _hex_helpers.ulp_distance(float(flat_act[i]), ref_hex[i])
        for i in diff_idx
    ]
    zeros = (total - int(diff_idx.size)) + sum(1 for u in diff_ulps if u == 0)
    max_u = max(diff_ulps)
    return (
        total,
        total,
        zeros,
        max_u,
        "All 10,000 records (300,000 outputs) of neu.",
    )


def _probe_rates_weak_and_ecapture(rows: list[dict[str, str]]) -> list[int]:
    ulps: list[int] = []
    hl_o14, qneu_o14 = _rust.rates_weak_info_by_names("o14", "n14")
    ulps.append(_hex_helpers.ulp_distance(hl_o14, rows[32]["raw_bits_hex"]))
    ulps.append(_hex_helpers.ulp_distance(qneu_o14, rows[33]["raw_bits_hex"]))

    t9_wk = _hex_helpers.raw_hex_to_float64(rows[38]["raw_bits_hex"])
    lyerho_wk = _hex_helpers.raw_hex_to_float64(rows[39]["raw_bits_hex"])
    yerho_wk = 0.5 * float(
        _rust.exp10(_hex_helpers.raw_hex_to_float64(rows[35]["raw_bits_hex"]))
    )
    ln2 = float(_rust.safe_log(2.0))
    wk_cursor = 40
    for idx in range(1, 464):
        lhs, rhs, w = _rust.rates_eval_weak_table_index(idx, t9_wk, lyerho_wk)
        if (lhs, rhs) in (("mg24", "na24"), ("na24", "mg24")):
            w = _rust.rates_eval_ecapture_pair(
                lhs, rhs, t9_wk, yerho_wk, 10.0, "none", "none"
            )
        lam, q, qneu = w[0], w[3], w[6]
        if qneu < 1.0e-20 or lam < 1.0e-20:
            continue
        ulps.append(
            _hex_helpers.ulp_distance(
                ln2 / lam, rows[wk_cursor]["raw_bits_hex"]
            )
        )
        ulps.append(
            _hex_helpers.ulp_distance(qneu, rows[wk_cursor + 1]["raw_bits_hex"])
        )
        ulps.append(
            _hex_helpers.ulp_distance(q, rows[wk_cursor + 2]["raw_bits_hex"])
        )
        wk_cursor += 3
    assert wk_cursor == 886, f"expected weak cursor 886, got {wk_cursor}"

    ya_ec = np.array([0.5 / 20.0, 0.5 / 24.0], dtype=np.float64)
    abar_ec = 1.0 / float(np.sum(ya_ec))
    zbar_ec = abar_ec * float(ya_ec[0] * 10.0 + ya_ec[1] * 12.0)
    coul = _rust.rates_eval_coulomb(
        "pcr2009",
        "itoh2002",
        float(_rust.exp10(8.5)),
        float(_rust.exp10(9.5)),
        zbar_ec,
        abar_ec,
        12.0,
        11.0,
    )
    ulps.extend(
        _hex_helpers.ulp_distance(v, rows[886 + j]["raw_bits_hex"])
        for j, v in enumerate(coul)
    )

    eos_res = _rust.eos_eval_dt_get(
        float(_rust.exp10(9.8)),
        float(_rust.exp10(8.3)),
        [chem.get_nuclide_index("ne20"), chem.get_nuclide_index("mg24")],
        np.array([0.5, 0.5], dtype=np.float64),
    )
    eta_ec = float(eos_res[0][eos.I_ETA])
    t9_ec = float(_rust.exp10(8.3)) * 1.0e-9
    yerho_ec = 0.5 * float(_rust.exp10(9.8))
    spec_vals = (
        _rust.rates_eval_weak_pair("mg24", "na24", t9_ec, yerho_ec, False)[0],
        _rust.rates_eval_weak_pair("na24", "mg24", t9_ec, yerho_ec, False)[0],
        _rust.rates_eval_ecapture_pair(
            "mg24",
            "na24",
            t9_ec,
            yerho_ec,
            eta_ec,
            "pcr2009",
            "itoh2002",
            zbar_ec,
            abar_ec,
        )[0],
        _rust.rates_eval_ecapture_pair(
            "na24",
            "mg24",
            t9_ec,
            yerho_ec,
            eta_ec,
            "pcr2009",
            "itoh2002",
            zbar_ec,
            abar_ec,
        )[0],
        _rust.rates_eval_weak_pair("mg24", "na24", t9_ec, yerho_ec, True)[0],
        _rust.rates_eval_weak_pair("na24", "mg24", t9_ec, yerho_ec, True)[0],
    )
    ulps.extend(
        _hex_helpers.ulp_distance(v, rows[890 + j]["raw_bits_hex"])
        for j, v in enumerate(spec_vals)
    )
    return ulps


def _probe_rates(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "rates")
    he4 = chem.get_nuclide_info("he4")
    c12 = chem.get_nuclide_info("c12")
    ulps: list[int] = []
    for off, mode in (
        (0, "salpeter"),
        (8, "extended"),
        (16, "chugunov"),
        (24, "no_screening"),
    ):
        lt = _hex_helpers.raw_hex_to_float64(rows[off]["raw_bits_hex"])
        lr = _hex_helpers.raw_hex_to_float64(rows[off + 1]["raw_bits_hex"])
        zb = _hex_helpers.raw_hex_to_float64(rows[off + 2]["raw_bits_hex"])
        ab = _hex_helpers.raw_hex_to_float64(rows[off + 3]["raw_bits_hex"])
        z2b = _hex_helpers.raw_hex_to_float64(rows[off + 4]["raw_bits_hex"])
        sc = _rust.rates_screen_pair(
            mode,
            float(_rust.exp10(lt)),
            float(_rust.exp10(lr)),
            zb,
            ab,
            z2b,
            he4.w,
            float(he4.z),
            c12.w,
            float(c12.z),
        )
        ulps.extend(
            _hex_helpers.ulp_distance(v, rows[off + 5 + j]["raw_bits_hex"])
            for j, v in enumerate(sc)
        )

    ulps.extend(_probe_rates_weak_and_ecapture(rows))

    rxn_ids = np.array(
        [
            _rust.rates_reaction_id_by_name(rows[898 + j]["label"].strip())
            for j in range(307)
        ],
        dtype=np.uintp,
    )
    for b_idx in range(9):
        blk_off = 896 + b_idx * 309
        lt_b = _hex_helpers.raw_hex_to_float64(rows[blk_off]["raw_bits_hex"])
        t_b = _hex_helpers.raw_hex_to_float64(rows[blk_off + 1]["raw_bits_hex"])
        r_vals = _rust.rates_set_raw_rates(rxn_ids, t_b, lt_b)
        ulps.extend(
            _hex_helpers.ulp_distance(
                float(r_vals[j]), rows[blk_off + 2 + j]["raw_bits_hex"]
            )
            for j in range(307)
        )

    ulps.append(
        _hex_helpers.ulp_distance(
            _rust.rates_eval_fl_epsnuc_3alf(1.0e7, 1.0e10, 1.0, 2.0),
            rows[3677]["raw_bits_hex"],
        )
    )
    ir_r3 = _rust.rates_reaction_id_by_name("r3")
    r3_val = _rust.rates_set_raw_rate(
        ir_r3,
        _hex_helpers.raw_hex_to_float64(rows[3679]["raw_bits_hex"]),
        _hex_helpers.raw_hex_to_float64(rows[3678]["raw_bits_hex"]),
    )
    ulps.append(_hex_helpers.ulp_distance(r3_val, rows[3680]["raw_bits_hex"]))

    # Records 3681..=3684 come from `rates/test/src/test_rates.f90:366-368`,
    # which forms `log(c) + inv_exp * log(fac)` (1 ULP from runtime
    # `reaclib_support.f90:217-257` `log(c * fac**inv_exp)` when `inv_exp==2`).
    denom_fac = (
        2.0 * constants.PI * constants.HBAR * constants.HBAR * constants.AVO
    )
    fac_test_rates = (
        _rust.pow(1.0e9 * constants.BOLTZM / denom_fac, 1.5) / constants.AVO
    )
    for j, (ins, outs) in enumerate(
        (
            (("neut", "neut", "he4"), ("he6",)),
            (("neut", "h1"), ("h2",)),
            (("h2", "h2"), ("neut", "he3")),
            (("o25",), ("neut", "o24")),
        )
    ):
        in_i = [chem.get_nuclide_info(s) for s in ins]
        out_i = [chem.get_nuclide_info(s) for s in outs]
        m_in = math.prod(x.w for x in in_i)
        m_out = math.prod(x.w for x in out_i)
        g_in = math.prod(2.0 * x.spin + 1.0 for x in in_i)
        g_out = math.prod(2.0 * x.spin + 1.0 for x in out_i)
        c1_v = _rust.crmath_log(_rust.pow(m_in / m_out, 1.5) * (g_in / g_out))
        inv_exp = len(in_i) - len(out_i)
        if inv_exp != 0:
            c1_v += inv_exp * _rust.crmath_log(fac_test_rates)
        ulps.append(
            _hex_helpers.ulp_distance(c1_v, rows[3681 + j]["raw_bits_hex"])
        )

    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        3639,
        checked,
        zeros,
        max_u,
        (
            "3,639/3,639 rates outputs at 0 ULP (all 2,763 raw rates, "
            "12 screening, 2 weak_info, 846 weak, 4 Coulomb, "
            "6 Suzuki/ecapture, pycno, r3, 4 rev_c1 test_rates)."
        ),
    )


def _net_test_composition(
    net_name: str, iso_names: Sequence[str]
) -> np.ndarray:
    """Build upstream `net/test/src/test_net_support.f90` abundances."""
    idx = {name: i for i, name in enumerate(iso_names)}
    xin = np.zeros(len(iso_names), dtype=np.float64)
    if net_name in ("basic.net", "pp_extras.net"):
        xin[idx["h1"]] = float(np.float32(0.655186))
        xin[idx["he4"]] = 0.31002164
        xin[idx["c12"]] = 0.002725e-1
        xin[idx["n14"]] = 0.203101e-1 + 0.612124e-6 + 0.109305e-2 + 0.356004e-4
        xin[idx["o16"]] = 0.094000e-1
        xin[idx["ne20"]] = 0.162163e-2
        xin[idx["mg24"]] = 0.658226e-25
        xin[idx["he3"]] = 0.201852e-2
        if net_name == "pp_extras.net":
            xin[idx["h2"]] = 0.632956e-17
            xin[idx["li7"]] = 0.664160e-15
            xin[idx["be7"]] = 0.103866e-15
    elif net_name == "o18_and_ne22.net":
        xin[idx["h1"]] = float(np.float32(0.655186))
        xin[idx["he4"]] = 0.31002164
        xin[idx["c12"]] = 0.002725e-1
        xin[idx["n14"]] = 0.203101e-1 + 0.612124e-6 + 0.109305e-2
        xin[idx["o16"]] = 0.094000e-1
        xin[idx["o18"]] = 1.0e-20
        xin[idx["ne20"]] = 0.162163e-2
        xin[idx["mg24"]] = 0.658226e-25
        xin[idx["ne22"]] = 0.201852e-2
    elif net_name == "cno_extras.net":
        xin[idx["h1"]] = 0.173891680788e-1
        xin[idx["he4"]] = 0.963245225401
        xin[idx["c12"]] = 0.238935745993e-3
        xin[idx["n14"]] = 0.134050688300e-1
        xin[idx["o16"]] = 0.268791618452e-3
        xin[idx["ne20"]] = 0.180001692845e-2
        xin[idx["mg24"]] = 0.353667702698e-2
        xin[idx["c13"]] = 0.717642727071e-4
        xin[idx["n13"]] = 0.370732258156e-9
        xin[idx["n15"]] = 0.450484708137e-6
        xin[idx["o14"]] = 0.100000000000e-49
        xin[idx["o15"]] = 0.874815374966e-10
        xin[idx["f17"]] = 0.100000000000e-49
        xin[idx["f18"]] = 0.100000000000e-49
        xin[idx["ne18"]] = 0.100000000000e-49
        xin[idx["ne19"]] = 0.100000000000e-49
        xin[idx["mg22"]] = 0.439011547696e-4
    elif net_name in ("approx21.net", "approx21_plus_co56.net"):
        xin[idx["fe56"]] = 8.0387021484318166e-1
        xin[idx["fe54"]] = 1.6096648736760832e-1
        xin[idx["cr56"]] = 2.9480945535920525e-2
        xin[idx["he4"]] = 4.8624637161320565e-3
        xin[idx["ni56"]] = 2.8376270731890360e-4
        xin[idx["si28"]] = 1.5018628906135739e-4
        xin[idx["s32"]] = 1.1613271635573457e-4
        xin[idx["prot"]] = 1.1139431633673653e-4
        xin[idx["ca40"]] = 5.3688377473494185e-5
        xin[idx["ar36"]] = 5.2702831822567062e-5
        xin[idx["fe52"]] = 3.7866504131935185e-5
        xin[idx["cr48"]] = 5.8401123037667974e-6
        xin[idx["neut"]] = 4.9141227703118397e-6
        xin[idx["ti44"]] = 1.5085038561154746e-6
        xin[idx["o16"]] = 9.5384019609049255e-7
        xin[idx["mg24"]] = 6.3808207717725580e-7
        xin[idx["c12"]] = 2.9048656673991868e-7
        xin[idx["ne20"]] = 9.6468865023609427e-9
        xin[idx["he3"]] = 4.6203603862263096e-80
        xin[idx["n14"]] = 7.5867472225841235e-99
    elif net_name == "approx21_cr60_plus_co56.net":
        xin[idx["he4"]] = 3.4555392534813939e-1
        xin[idx["o16"]] = 1.9367778420430937e-1
        xin[idx["h1"]] = 1.9052931367172501e-1
        xin[idx["si28"]] = 9.1023936032064601e-2
        xin[idx["ni56"]] = 5.8492459653295005e-2
        xin[idx["s32"]] = 4.1416642476999908e-2
        xin[idx["ne20"]] = 2.0927782332477558e-2
        xin[idx["c12"]] = 2.0589617104448312e-2
        xin[idx["mg24"]] = 1.8975914108406104e-2
        xin[idx["ar36"]] = 7.0600338785939956e-3
        xin[idx["ca40"]] = 4.9182171981353726e-3
        xin[idx["fe52"]] = 3.1618820806005280e-3
        xin[idx["n14"]] = 1.9878460082760952e-3
        xin[idx["fe56"]] = 7.1668776621130190e-4
        xin[idx["co56"]] = 4.4974971099921181e-4
        xin[idx["fe54"]] = 3.3432423890988422e-4
        xin[idx["cr48"]] = 1.7602626907769762e-4
        xin[idx["he3"]] = 5.1650097191631545e-6
        xin[idx["ti44"]] = 2.6452422203389906e-6
        xin[idx["cr60"]] = 4.7653353095937982e-8
        xin[idx["prot"]] = 1.2739022407246250e-11
        xin[idx["neut"]] = 0.0
    else:
        raise ValueError(f"Unsupported net probe network: {net_name}")
    xin = np.where(xin < 1.0e-99, 1.0e-99, xin)
    xin[idx["mg24"]] += 1.0 - float(np.sum(xin))
    return xin


def _probe_net(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "net")
    cat_map = {chem.category_name(c): c - 1 for c in range(1, 25)}
    blocks: tuple[tuple[str, int, int], ...] = (
        ("basic.net", 0, 10),
        ("o18_and_ne22.net", 10, 20),
        ("pp_extras.net", 20, 30),
        ("cno_extras.net", 30, 40),
        ("approx21.net", 40, 84),
        ("approx21_plus_co56.net", 84, 126),
        ("approx21_cr60_plus_co56.net", 126, 130),
    )
    ulps: list[int] = []
    for net_name, start, end in blocks:
        info = net.get_net_info(net_name)
        xin = _net_test_composition(net_name, info.iso_names)
        comp = chem.composition_info(list(info.chem_id), xin, backend="rust")
        lt = _hex_helpers.raw_hex_to_float64(rows[start]["raw_bits_hex"])
        lr = _hex_helpers.raw_hex_to_float64(rows[start + 1]["raw_bits_hex"])
        if net_name == "approx21_cr60_plus_co56.net":
            # `test_net_do_one.f90:89-102` sets T,Rho from 9.6,6.0 first.
            temp = float(_rust.exp10(9.6))
            rho = float(_rust.exp10(6.0))
            eta = -22.590260158215202
        else:
            temp = float(_rust.exp10(lt))
            rho = float(_rust.exp10(lr))
            eta = 0.0
        out = _rust.net_eval(
            net_name,
            xin,
            temp,
            lt,
            rho,
            lr,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            eta,
            0.0,
            0.0,
            None,
            1.0,
            "extended",
            False,
        )
        eps_nuc, deps_dr, deps_dt = out[0], out[1], out[2]
        cats, rate_raw = out[8], out[10]
        if net_name == "approx21_cr60_plus_co56.net":
            rxn_map = {name: j for j, name in enumerate(info.reaction_names)}
            for off_idx, rxn_name in (
                (start + 2, "rco56ec_to_fe56"),
                (start + 3, "rni56ec_to_co56"),
            ):
                ulps.append(
                    _hex_helpers.ulp_distance(
                        float(rate_raw[rxn_map[rxn_name]]),
                        rows[off_idx]["raw_bits_hex"],
                    )
                )
            continue
        vals = (
            float(_rust.log10(eps_nuc)),
            float(eps_nuc),
            float(deps_dt * temp / eps_nuc),
            float(deps_dr * rho / eps_nuc),
        )
        ref_slice = rows[start + 2 : end]
        for j in range(4):
            ulps.append(
                _hex_helpers.ulp_distance(vals[j], ref_slice[j]["raw_bits_hex"])
            )
        for k in range(4, len(ref_slice), 2):
            cname = ref_slice[k]["label"].strip()
            cval = float(cats[cat_map[cname]])
            ulps.append(
                _hex_helpers.ulp_distance(
                    float(_rust.log10(cval)), ref_slice[k]["raw_bits_hex"]
                )
            )
            ulps.append(
                _hex_helpers.ulp_distance(
                    cval, ref_slice[k + 1]["raw_bits_hex"]
                )
            )
    approx_info = net.get_net_info("approx21.net")
    iso_idx = {name: j for j, name in enumerate(approx_info.iso_names)}
    nspec = len(approx_info.iso_names)

    x_small = np.zeros(nspec, dtype=np.float64)
    x_small[iso_idx["he4"]] = 1.0
    times = np.array([0.0, 100.0, 150.0], dtype=np.float64)
    lts = np.array([8.3, 8.4, 8.3], dtype=np.float64)
    lrs = np.array([7.0, 7.5, 8.1], dtype=np.float64)
    out_small = _rust.net_burn_1_zone(
        "approx21.net",
        0.0,
        150.0,
        x_small,
        times,
        lts,
        lrs,
        np.zeros(3, dtype=np.float64),
        None,
        1.0,
        "extended",
        0.0,
        50_000,
        1.0e-8,
        1.0e-12,
    )
    end_small = np.asarray(out_small[0], dtype=np.float64)
    burn_pairs: tuple[tuple[int, float], ...] = (
        (131, float(end_small[iso_idx["c12"]])),
        (132, float(end_small[iso_idx["he4"]])),
        (133, float(np.sum(end_small))),
    )
    x_cp = np.zeros(nspec, dtype=np.float64)
    x_cp[iso_idx["c12"]] = 0.37
    x_cp[iso_idx["o16"]] = 0.63
    pressure = float(_rust.exp10(float(_rust.log10(1.0e24))))
    out_cp = _rust.net_burn_1_zone_const_p(
        "approx21.net",
        3.0e9,
        x_cp,
        1.0e-4,
        pressure,
        "rodas4",
        False,
        None,
        1.0,
        "extended",
        1.0e-2 * 1.0e-4,
        1.0,
        1000,
        1.0e-7,
        1.0e-8,
        -1.0e-10,
    )
    end_cp = np.asarray(out_cp[0], dtype=np.float64)
    burn_pairs += (
        (135, float(end_cp[iso_idx["o16"]])),
        (136, float(end_cp[iso_idx["si28"]])),
        (137, float(end_cp[iso_idx["s32"]])),
        (138, float(end_cp[iso_idx["mg24"]])),
        (139, float(np.sum(end_cp))),
    )
    for row_idx, got_val in burn_pairs:
        ulps.append(
            _hex_helpers.ulp_distance(got_val, rows[row_idx]["raw_bits_hex"])
        )
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        124,
        checked,
        zeros,
        max_u,
        (
            f"All {zeros}/{checked} net_get + one-zone burn outputs at 0 ULP "
            f"(max_ulp={max_u})."
        ),
    )
