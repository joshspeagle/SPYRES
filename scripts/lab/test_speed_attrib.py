#!/usr/bin/env python3
"""Unit tests for ``scripts/lab/speed_attrib.py``."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import speed_attrib as sa


def _write_history(
    path: Path,
    rows: list[tuple[int, float, int, int]],
) -> None:
    """Write a minimal 6-line MESA-layout ``history.data`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "version_number   26.4.1",
        "1",
        "synthetic",
        "",
        "1 2 3 4",
        "model_number star_age num_zones num_iters",
    ]
    body = [f"{m} {age:.12e} {nz} {it}" for m, age, nz, it in rows]
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def _write_steps_tsv(
    path: Path,
    rows: list[dict[str, float | int]],
) -> None:
    """Write a synthetic ``steps.tsv`` file."""
    cols = [
        "iterations",
        "wall_s",
        "tries",
        *sa.ALL_PART_COLS,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(cols)]
    for row in rows:
        lines.append("\t".join(str(row.get(c, 0)) for c in cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mesa_ref(
    ref_root: Path,
    case: str,
    stage_runs: list[dict[str, float | int]],
    histories: list[list[tuple[int, float, int, int]]],
    retries: int = 0,
) -> None:
    """Write synthetic ``case_result.json`` and history files."""
    case_dir = ref_root / case
    case_dir.mkdir(parents=True, exist_ok=True)
    hist_rels: list[str] = []
    if len(histories) == 1:
        rel = "LOGS/history.data"
        _write_history(case_dir / rel, histories[0])
        hist_rels.append(rel)
    else:
        for idx, hrows in enumerate(histories, start=1):
            rel = f"stage_logs/part_{idx:02d}/history.data"
            _write_history(case_dir / rel, hrows)
            hist_rels.append(rel)
    payload = {
        "steps": sum(int(s["steps"]) for s in stage_runs),
        "retries": retries,
        "stage_runs": stage_runs,
        "history_files": hist_rels,
    }
    (case_dir / "case_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


class SpeedAttribTest(unittest.TestCase):
    """Tests covering decomposition, multi-stage split, flags, and deltas."""

    def test_single_stage_exact_decomposition_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "alpha_star",
                [{"steps": 100, "mesa_runtime_min": 2.0, "retries": 3}],
                [[(1, 1.0e6, 400, 4), (100, 2.0e6, 600, 6)]],
                retries=3,
            )
            run_dir = root / "curr" / "alpha_star"
            _write_history(
                run_dir / "LOGS" / "history.data",
                [(1, 1.0e6, 200, 2), (80, 2.02e6, 300, 3)],
            )
            _write_steps_tsv(
                run_dir / "steps.tsv",
                [
                    {
                        "iterations": 2,
                        "wall_s": 0.125,
                        "tries": 1,
                        "s_transport_ms": 75.0,
                        "s_structure_ms": 31.25,
                        "s_prepare_ms": 18.75,
                        "eos_ms": 25.0,
                        "kap_ms": 12.5,
                        "net_ms": 6.25,
                    }
                    for _ in range(79)
                ]
                + [
                    {
                        "iterations": 2,
                        "wall_s": 0.125,
                        "tries": 2,
                        "s_transport_ms": 75.0,
                        "s_structure_ms": 31.25,
                        "s_prepare_ms": 18.75,
                        "eos_ms": 25.0,
                        "kap_ms": 12.5,
                        "net_ms": 6.25,
                    }
                ],
            )
            records = sa.compute_records([root / "curr"], mesa_ref)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertFalse(rec.stretch_mismatch)
            self.assertAlmostEqual(rec.mesa_wall_s, 120.0, places=12)
            self.assertAlmostEqual(rec.ours_wall_s, 10.0, places=12)
            # 120 / 10 = 12.0; steps=100/80=1.25; rounds=5.0/2.0=2.5;
            # layers=500/250=2.0; rest=12/(1.25*2.5*2)=1.92.
            self.assertAlmostEqual(rec.speedup, 12.0, places=12)
            self.assertAlmostEqual(rec.steps_ratio, 1.25, places=12)
            self.assertAlmostEqual(rec.rounds_ratio, 2.5, places=12)
            self.assertAlmostEqual(rec.layers_ratio, 2.0, places=12)
            self.assertAlmostEqual(rec.per_layer_round_ratio, 1.92, places=12)
            self.assertAlmostEqual(
                rec.steps_ratio
                * rec.rounds_ratio
                * rec.layers_ratio
                * rec.per_layer_round_ratio,
                rec.speedup,
                places=12,
            )
            self.assertEqual(rec.mesa_retries, 3)
            self.assertEqual(rec.ours_retries, 1)
            self.assertAlmostEqual(rec.end_age_gap or 0.0, 0.01, places=12)
            self.assertEqual(rec.top_stages[0][0], "transport")
            self.assertAlmostEqual(rec.top_stages[0][1], 0.6, places=12)
            self.assertEqual(rec.top_ops[0][0], "eos")
            self.assertAlmostEqual(rec.top_ops[0][1], 0.2, places=12)

            summary = sa.summarize(records)
            self.assertEqual(summary.matched_count, 1)
            self.assertEqual(summary.total_mesa_retries, 3)
            self.assertEqual(summary.total_ours_retries, 1)
            self.assertEqual(summary.transport_heavy_cases, ["alpha_star"])
            self.assertAlmostEqual(summary.speedup_geomean or 0.0, 12.0)

    def test_stretch_mismatch_and_multistage_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "beta_chain",
                [
                    {"steps": 20, "mesa_runtime_min": 0.5, "retries": 0},
                    {"steps": 100, "mesa_runtime_min": 1.0, "retries": 1},
                ],
                [
                    [(1, 1.0, 150, 2), (20, 2.0, 150, 2)],
                    [(1, 2.0, 150, 3), (100, 10.0, 150, 3)],
                ],
                retries=1,
            )
            # Only 1 of 2 stages present -> stage_count_mismatch flag.
            p1 = root / "curr" / "beta_chain" / "part_01"
            _write_history(
                p1 / "LOGS" / "history.data", [(1, 1.0, 150, 2)] * 10
            )
            _write_steps_tsv(
                p1 / "steps.tsv",
                [{"iterations": 2, "wall_s": 0.1, "tries": 1}] * 10,
            )
            (p1 / "run.txt").write_text(
                "case: test_suite/beta_chain/inlist\n", encoding="utf-8"
            )
            recs_missing = sa.compute_records([root / "curr"], mesa_ref)
            self.assertEqual(len(recs_missing), 1)
            self.assertTrue(recs_missing[0].stretch_mismatch)
            self.assertIn(
                "stage_count_1_vs_2", recs_missing[0].mismatch_reasons
            )
            self.assertIn(
                "steps_ratio_2.00_outside_[0.70,1.45]",
                recs_missing[0].mismatch_reasons,
            )

            # Add stage 2 with matched step count.
            p2 = root / "curr" / "beta_chain" / "part_02"
            _write_history(
                p2 / "LOGS" / "history.data", [(1, 10.0, 150, 3)] * 100
            )
            _write_steps_tsv(
                p2 / "steps.tsv",
                [{"iterations": 3, "wall_s": 0.05, "tries": 1}] * 100,
            )
            (p2 / "run.txt").write_text(
                "case: test_suite/beta_chain/inlist\n", encoding="utf-8"
            )
            recs = sa.compute_records([root / "curr"], mesa_ref)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0].stage_label, "part_01")
            self.assertEqual(recs[1].stage_label, "part_02")
            self.assertTrue(recs[0].stretch_mismatch)
            self.assertFalse(recs[1].stretch_mismatch)
            self.assertAlmostEqual(recs[1].speedup, 12.0, places=12)

    def test_batch_folder_with_distinct_stars_stays_separate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "star_one",
                [{"steps": 40, "mesa_runtime_min": 1.0, "retries": 0}],
                [[(1, 1.0e5, 200, 2), (40, 2.0e5, 200, 2)]],
            )
            _write_mesa_ref(
                mesa_ref,
                "star_two",
                [{"steps": 60, "mesa_runtime_min": 2.0, "retries": 0}],
                [[(1, 1.0e7, 300, 3), (60, 2.0e7, 300, 3)]],
            )
            batch = root / "batch" / "cases"
            for name, steps, zones, age in [
                ("star_one", 40, 200, 2.0e5),
                ("star_two", 60, 300, 2.0e7),
            ]:
                d = batch / f"run_{name}"
                _write_history(
                    d / "LOGS" / "history.data", [(1, age, zones, 2)] * steps
                )
                _write_steps_tsv(
                    d / "steps.tsv",
                    [{"iterations": 2, "wall_s": 0.1, "tries": 1}] * steps,
                )
                (d / "run.txt").write_text(
                    f"case: test_suite/{name}/inlist\n", encoding="utf-8"
                )
            recs = sa.compute_records([root / "batch"], mesa_ref)
            self.assertEqual([r.case for r in recs], ["star_one", "star_two"])
            self.assertEqual(
                [r.stage_label for r in recs], ["single", "single"]
            )
            self.assertAlmostEqual(recs[0].end_age_gap or 0.0, 0.0, places=12)
            self.assertAlmostEqual(recs[1].end_age_gap or 0.0, 0.0, places=12)
            self.assertEqual(recs[0].ours_steps, 40)
            self.assertEqual(recs[1].ours_steps, 60)

    def test_unknown_sibling_stage_does_not_merge_into_known_case(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "known_case",
                [
                    {"steps": 20, "mesa_runtime_min": 0.5, "retries": 0},
                    {"steps": 40, "mesa_runtime_min": 1.0, "retries": 0},
                ],
                [
                    [(1, 1.0, 100, 2), (20, 2.0, 100, 2)],
                    [(1, 2.0, 100, 2), (40, 4.0, 100, 2)],
                ],
            )
            parent = root / "curr" / "known_case"
            known = parent / "part_01"
            _write_history(
                known / "LOGS" / "history.data", [(1, 2.0, 100, 2)] * 20
            )
            _write_steps_tsv(
                known / "steps.tsv",
                [{"iterations": 2, "wall_s": 0.1, "tries": 1}] * 20,
            )
            (known / "run.txt").write_text(
                "case: test_suite/known_case/inlist\n", encoding="utf-8"
            )
            # Sibling with unknown name and no run.txt must stay separate.
            unknown = parent / "mystery_extra"
            _write_history(
                unknown / "LOGS" / "history.data", [(1, 9.0, 100, 2)] * 5
            )
            _write_steps_tsv(
                unknown / "steps.tsv",
                [{"iterations": 2, "wall_s": 0.1, "tries": 1}] * 5,
            )
            grouped = dict(sa.group_runs_by_case([root / "curr"]))
            self.assertEqual(
                sorted(grouped.keys()), ["known_case", "mystery_extra"]
            )
            self.assertEqual(len(grouped["known_case"]), 1)
            self.assertEqual(len(grouped["mystery_extra"]), 1)
            recs = sa.compute_records([root / "curr"], mesa_ref)
            self.assertEqual([r.case for r in recs], ["known_case"])
            self.assertTrue(recs[0].stretch_mismatch)
            self.assertIn("stage_count_1_vs_2", recs[0].mismatch_reasons)

    def test_overlapping_run_dirs_are_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "dup_star",
                [{"steps": 25, "mesa_runtime_min": 0.5, "retries": 0}],
                [[(1, 1.0, 200, 2), (25, 2.0, 200, 2)]],
            )
            batch = root / "batch"
            cases_dir = batch / "cases"
            star = cases_dir / "dup_star"
            _write_history(
                star / "LOGS" / "history.data", [(1, 2.0, 200, 2)] * 25
            )
            _write_steps_tsv(
                star / "steps.tsv",
                [{"iterations": 2, "wall_s": 0.1, "tries": 1}] * 25,
            )
            (star / "run.txt").write_text(
                "case: test_suite/dup_star/inlist\n", encoding="utf-8"
            )
            # Passing parent, intermediate, and exact run dir yields 1 entry.
            grouped = dict(sa.group_runs_by_case([batch, cases_dir, star]))
            self.assertEqual(list(grouped.keys()), ["dup_star"])
            self.assertEqual(len(grouped["dup_star"]), 1)
            recs = sa.compute_records([batch, cases_dir, star], mesa_ref)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].stage_label, "single")
            self.assertFalse(recs[0].stretch_mismatch)

    def test_deltas_and_cli_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesa_ref = root / "mesa"
            _write_mesa_ref(
                mesa_ref,
                "gamma_star",
                [{"steps": 50, "mesa_runtime_min": 1.0, "retries": 0}],
                [[(1, 1.0, 300, 4), (50, 5.0, 300, 4)]],
            )
            for tag, wall in [("prev", 0.4), ("curr", 0.2)]:
                rd = root / tag / "gamma_star"
                _write_history(
                    rd / "LOGS" / "history.data", [(1, 5.0, 300, 4)] * 50
                )
                _write_steps_tsv(
                    rd / "steps.tsv",
                    [
                        {
                            "iterations": 4,
                            "wall_s": wall,
                            "tries": 1,
                            "eos_ms": 100.0,
                        }
                    ]
                    * 50,
                )

            for fmt in ("text", "tsv", "json"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = sa.main(
                        [
                            "--mesa-ref-dir",
                            str(mesa_ref),
                            "--run-dir",
                            str(root / "curr"),
                            "--prev-run-dir",
                            str(root / "prev"),
                            "--label",
                            "v2",
                            "--prev-label",
                            "v1",
                            "--format",
                            fmt,
                        ]
                    )
                self.assertEqual(rc, 0)
                out = buf.getvalue()
                if fmt == "json":
                    data = json.loads(out)
                    self.assertEqual(data["label"], "v2")
                    self.assertEqual(data["prev_label"], "v1")
                    self.assertEqual(len(data["deltas"]), 1)
                    d = data["deltas"][0]
                    self.assertTrue(
                        math.isclose(d["wall_speed_ratio"], 2.0, rel_tol=1e-12)
                    )
                    self.assertTrue(
                        math.isclose(d["wall_delta_s"], -10.0, rel_tol=1e-12)
                    )
                elif fmt == "tsv":
                    self.assertIn("gamma_star", out)
                    self.assertIn("delta_case", out)
                else:
                    self.assertIn("delta (v1 -> v2)", out)
                    self.assertIn("gamma_star", out)


if __name__ == "__main__":
    unittest.main()
