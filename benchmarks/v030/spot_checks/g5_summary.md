# G5 Off-Default MESA 26.4.1 Spot Checks (#2218)

- **Experiment:** `g5-mesa-off-default-spot-checks` (`registration_hash`: `c9b3a5d51fd0244163d87378b613a11204a4f3b06734902941139b5b12c941d5`)
- **Ledger:** `g5_mesa_ledger.jsonl` (`rows = 7`, `problems = ()`)
- **Overall verdict:** **`pass_bitwise`** — **`48,954 / 48,954`** cells IEEE-754 bitwise equal (`0` physics diffs, `max_abs_diff_physics = 0.0`, `max_rel_diff_physics = 0.0`, `excluded_wall_clock_cols = []`).
- **Scorer-unit note:** Zero bit differences were detected on any arm, so scorer-unit comparison was not triggered.
- **Note:** `16M_predictive_mix_C2` ran `193` steps (`15` retries, `1168` zones) and wrote `183` history rows matching the frozen engine `183/183`.

## Results

| Arm | Term code | Steps (retries) | Zones | `wall_s` | Rows (M/F) | Physics bitwise | `phys_diff` | `verdict` |
| :-- | :-- | :-- | --: | --: | :-- | :-- | --: | :-- |
| `1.3M_ms_high_Z_C2` | `log_L_upper_limit` | 107 (16) | 637 | 49 | 107/107 | **60/60** | 0 | **`pass_bitwise`** |
| `1.3M_ms_high_Z_F` | `log_L_upper_limit` | 471 (0) | 2386 | 599 | 471/471 | **60/60** | 0 | **`pass_bitwise`** |
| `16M_predictive_mix_C2` | `xa_central_lower_limit` | 193 (15) | 1168 | 115 | 183/183 | **78/78** | 0 | **`pass_bitwise`** |

## SHA-256 Provenance

| Arm | `patched_inlist_sha256` | `mesa_history_sha256` | `frozen_history_sha256` | `compare_sha256` |
| :-- | :-- | :-- | :-- | :-- |
| `1.3M_ms_high_Z_C2` | `9a7d67caaea67a6426bb7469b8bd6b0bed368f9ee3ec9c4a8125b0bcbc11a952` | `ee4b9f2fa778cfa403ed98027fe46f1a6ee9a7113f5bbce90da21cca92505430` | `63e9f90b86b04a074b94d5b93d88f801dabfb195d97b56f450c33aa69ca16cca` | `aaee0d5aae52734431f81655571c36543630e51c14dce10f0a469406b45fcade` |
| `1.3M_ms_high_Z_F` | `5d9acfbf342b3ffe7abd2bd7cc1c86f194e733463c15956c5376039c72782327` | `76bbc07d72b4f477b42222093174ed5e00351464147a8cb063c6ba7f82d8b64e` | `859069dac0c54201f13d466e6e2aa40f024cda11b87254c9531cd7f8facfd3d2` | `8a36bc1bcf0e6ab4099ed305504a49d0501d00fc4d7daf2c3e4a4e327032bc6b` |
| `16M_predictive_mix_C2` | `e24d61546db5d3ea89fc106a8915f19f7430296a1a8090bc141521a5b8d2dce9` | `6356dbed547088d03dd733b1e32f1ab43763f0bf58dbfc7021f6948daadae8d9` | `fabb6e24a4423bdbb20c65d8de732822deff6a109f3a35dc06aa9fb414186de0` | `b2113f1873dd51b31a82310097782bd76edc98ab50b48e8ff06903b93abd9b37` |
