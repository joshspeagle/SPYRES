# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the hosted ``lab-round.yml`` matrix planner and table."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import unittest
import unittest.mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / ".github" / "lab-round" / "manifest.json"
SCRIPTS = ROOT / "scripts" / "ci"
RUNNER = SCRIPTS / "lab_round_runner.py"
TABLE = SCRIPTS / "lab_round_table.py"

sys.path.insert(0, str(SCRIPTS))
import lab_round_runner as lrr  # noqa: E402
import lab_round_table as lrt  # noqa: E402


class TestLabRoundPlan(unittest.TestCase):
    """Verify planning of default parts, optional chains and the full list."""

    def test_run_makes_relative_paths_absolute(self) -> None:
        argv = ["run", "--group-id", "g", "--parts", "p"]
        for name in (
            "manifest",
            "bins-dir",
            "repl-root",
            "mesa-dir",
            "data-dir",
            "cache-dir",
            "out-dir",
        ):
            argv += [f"--{name}", f"some/{name}"]
        with unittest.mock.patch.object(lrr, "cmd_run", return_value=0) as run:
            self.assertEqual(lrr.main(argv), 0)
        args = run.call_args.args[0]
        self.assertEqual(args.repl_root, pathlib.Path.cwd() / "some/repl-root")
        for value in vars(args).values():
            if isinstance(value, pathlib.Path):
                self.assertTrue(value.is_absolute(), value)

    def test_all_covers_143_parts_106_cases_incl_pisn_p1_to_p7(self) -> None:
        entries = lrr.load_manifest(MANIFEST)
        self.assertEqual(len(entries), 219)
        cases = {str(e["case"]) for e in entries}
        self.assertEqual(len(cases), 106)

        counted_cases = {str(e["case"]) for e in entries if e["counted"]}
        not_counted_cases = {
            str(e["case"]) for e in entries if not e["counted"]
        }
        self.assertEqual(len(counted_cases), 104)
        self.assertEqual(
            not_counted_cases, {"15M_dynamo", "20M_z2m2_high_rotation"}
        )

        groups = lrr.resolve_selected_groups(entries, "all")
        self.assertEqual(len(groups), 108)
        flat = [p for g in groups for p in g["parts"]]
        self.assertEqual(len(flat), 143)

        # pisn p1..p7 must be ONE 7-part chain in every whole round `all`.
        pisn_g = [
            g for g in groups if any(p.startswith("pisn") for p in g["parts"])
        ]
        self.assertEqual(len(pisn_g), 1)
        self.assertEqual(len(pisn_g[0]["parts"]), 7)

        seen_gids: set[str] = set()
        for g in groups:
            gid = str(g["group_id"])
            self.assertRegex(gid, r"^[A-Za-z0-9._-]+$")
            self.assertNotIn(gid, seen_gids)
            seen_gids.add(gid)
            self.assertGreaterEqual(int(g["timeout_minutes"]), 15)
            self.assertLessEqual(int(g["timeout_minutes"]), 350)

    def test_optional_and_all_plus_optional_presets_are_one_job_per_case(
        self,
    ) -> None:
        entries = lrr.load_manifest(MANIFEST)

        opt_groups = lrr.resolve_selected_groups(entries, "optional")
        self.assertEqual(len(opt_groups), 42)
        self.assertEqual(sum(len(g["parts"]) for g in opt_groups), 134)
        # 1.4M_ms_op_mono branching p1 -> p2, p3 must sit in ONE job in order.
        op_g = [
            g for g in opt_groups if g["group_id"].startswith("1.4M_ms_op_mono")
        ]
        self.assertEqual(len(op_g), 1)
        self.assertEqual(len(op_g[0]["parts"]), 3)
        self.assertEqual(
            op_g[0]["parts"][0], "1.4M_ms_op_mono_p1_1.4M_ms_initial_model"
        )
        self.assertEqual(op_g[0]["parts"][1], "1.4M_ms_op_mono")
        self.assertEqual(
            op_g[0]["parts"][2], "1.4M_ms_op_mono_p3_1.4M_ms_op_mono_alt"
        )

        fast_groups = lrr.resolve_selected_groups(entries, "optional_fast")
        self.assertEqual(len(fast_groups), 39)

        full_groups = lrr.resolve_selected_groups(entries, "all+optional")
        self.assertEqual(
            len(full_groups), 107
        )  # 106 cases + 7M_prems_to_AGB_half
        self.assertEqual(sum(len(g["parts"]) for g in full_groups), 219)

    def test_parse_mesa_mod_and_compare_extracts_mass_L_Teff_and_center_x(
        self,
    ) -> None:
        import tempfile

        mod_text = "\n".join(
            [
                "! synthetic MESA .mod fixture",
                "  36 -- model for mesa/star",
                "  M/Msun      1.3000000000000000D+00",
                "  model_number 165",
                "  star_age    2.0865000933931500D+07",
                "  n_shells    2",
                "  Teff        6.0066965669723486D+03",
                "  lnd lnT lnR L dq h1 he4 c12 o16",
                "  1 -16.1 8.7 25.2 7.6004817658860837D+33 1.0D-12 0.64D0 0.32D0 6.89D-3 1.88D-2",  # noqa: E501
                "  2  4.0 16.5 18.4 2.1805605291454077D+28 7.8D-08 6.39542260D-01 3.20149533D-01 5.28D-3 1.87D-2",  # noqa: E501
                "  previous model",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "sample.mod"
            p.write_text(mod_text, encoding="utf-8")
            m = lrt.parse_mesa_mod(p)
        self.assertAlmostEqual(m["star_mass"], 1.3, places=12)
        self.assertAlmostEqual(m["log_Teff"], 3.7786357, places=5)
        self.assertGreater(m["log_L"], 0.29)
        self.assertAlmostEqual(m["center_h1"], 0.63954226, places=6)
        self.assertAlmostEqual(m["center_he4"], 0.32014953, places=6)
        cmp = lrt.compare_end_vs_mesa_mod(m, m)
        self.assertEqual(cmp["diff_star_mass"], 0.0)
        self.assertEqual(cmp["max_center_x_abs_diff"], 0.0)

    def test_every_chain_is_in_one_group_and_in_dependency_order(self) -> None:
        entries = lrr.load_manifest(MANIFEST)
        by_id = {str(e["run_id"]): e for e in entries}
        groups = lrr.resolve_selected_groups(entries, "all")
        owner: dict[str, str] = {}
        pos: dict[str, int] = {}
        chain_count = 0
        for g in groups:
            parts: list[str] = list(g["parts"])
            if len(parts) > 1:
                chain_count += 1
            for idx, pid in enumerate(parts):
                owner[pid] = str(g["group_id"])
                pos[pid] = idx

        self.assertEqual(chain_count, 16)
        for pid, entry in by_id.items():
            if not entry.get("in_default_all", True):
                continue
            parent = entry.get("depends_on")
            if parent is not None and parent in owner:
                self.assertEqual(owner[pid], owner[str(parent)])
                self.assertLess(pos[str(parent)], pos[pid])

    def test_selecting_any_chain_member_pulls_full_chain_in_order(self) -> None:
        entries = lrr.load_manifest(MANIFEST)
        groups = lrr.resolve_selected_groups(entries, "make_co_wd_p4")
        self.assertEqual(len(groups), 1)
        self.assertEqual(
            groups[0]["parts"],
            [
                "make_co_wd_p1",
                "make_co_wd_p2",
                "make_co_wd_p3",
                "make_co_wd_p4",
                "make_co_wd_p5",
            ],
        )

    def test_carbon_kh_first_proof_and_special_bundles(self) -> None:
        entries = lrr.load_manifest(MANIFEST)
        g_ck = lrr.resolve_selected_groups(entries, "carbon_kh")
        self.assertEqual(len(g_ck), 1)
        self.assertEqual(g_ck[0]["parts"], ["carbon_kh"])
        self.assertEqual(g_ck[0]["bundles"], [])
        self.assertTrue(g_ck[0]["counted"])

        g_op = lrr.resolve_selected_groups(entries, "1.4M_ms_op_mono")
        self.assertEqual(g_op[0]["bundles"], ["op_mono_master_grid"])
        self.assertTrue(g_op[0]["needs_disk_prune"])

        g_rl = lrr.resolve_selected_groups(entries, "radiative_levitation")
        self.assertEqual(g_rl[0]["bundles"], ["op_mono_op4stars"])

        g_13 = lrr.resolve_selected_groups(entries, "make_pre_ccsn_13bvn")
        self.assertEqual(g_13[0]["bundles"], ["mesa_13bvn_full_chain"])

        g_20 = lrr.resolve_selected_groups(entries, "20M_z2m2_high_rotation")
        self.assertEqual(len(g_20), 1)
        self.assertFalse(g_20[0]["counted"])
        self.assertGreaterEqual(int(g_20[0]["timeout_minutes"]), 120)

    def test_unknown_part_name_raises_and_exits_nonzero(self) -> None:
        entries = lrr.load_manifest(MANIFEST)
        with self.assertRaises(ValueError):
            lrr.resolve_selected_groups(entries, "does_not_exist_star")

        proc = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "plan",
                "--manifest",
                str(MANIFEST),
                "--parts",
                "does_not_exist_star",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("does_not_exist_star", proc.stderr)

    def test_plan_cli_json_is_valid_matrix(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "plan",
                "--manifest",
                str(MANIFEST),
                "--parts",
                "1M_pre_ms_to_wd_p1_start wd_cool_0.6M make_pre_ccsn_13bvn "
                "custom_colors custom_rates double_bh twin_studies "
                "astero_gyre radiative_levitation",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.splitlines()
        self.assertTrue(lines[0].startswith("PLAN groups=9 parts=10 "))
        matrix = json.loads(lines[1])
        self.assertEqual(len(matrix["include"]), 9)
        self.assertEqual(sum(len(g["parts"]) for g in matrix["include"]), 10)
        self.assertTrue(
            re.match(r"^[A-Za-z0-9._-]+$", matrix["include"][0]["group_id"])
        )


if __name__ == "__main__":
    unittest.main()
