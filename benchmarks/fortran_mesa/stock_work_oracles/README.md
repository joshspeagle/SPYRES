# Stock MESA 26.4.1 Work Template Oracles

Committed references and provenance records for the three stock MESA `26.4.1` work templates (`star/work`, `binary/work`, and `astero/work`):

- `run_stock_work_oracles.sh`: regenerates the MESA `26.4.1` references and `mesa_26_4_1_stock_work_manifest.tsv` (`binary_work_1000` is capped externally via `inlist_k5_cap` and `inlist1_k5_cap` without modifying stock inlists).
- `mesa_26_4_1_stock_work_manifest.tsv`: provenance headers, `cap_note_binary_work_1000` (`capped at 1000 binary models: stock template sets no termination`), and raw plus header-masked SHA-256 digests for all 50 emitted files (11 committed, 39 uncommitted intermediate profiles).
- `comparison_summary.json`: saved output of `compare_stock_work_outputs` for all three scenarios alongside step counts, terminations, `astero_work` best-model summary, single-machine wall-clock timings, and `run_record_gate` summary counts.
- `star_work/run_record.json`, `binary_work_1000/run_record.json`, `astero_work/run_record.json`: execution records from `spyres run --numerics-mode strict` with host path prefixes redacted (`<MESA_DIR>` for the MESA installation root and `<STAGE_DIR>` for the temporary staging root). No physics, step, warning, event, or `run_record_gate` fields were altered.
