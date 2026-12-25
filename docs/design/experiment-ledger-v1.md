# Experiment ledger v1 (`spyres-exp-ledger/1`)

Status: design, v0.3.0 lab (`#2212`, part of `#2205`). This page fixes the file format and the validity rules of the
experiment ledger described in [the `spyres` engine design](spyres-engine-v030.md) (section 5.7). It records no results.

## 1. Purpose

Every comparison of methods in the lab is an experiment. Its hypothesis, arms, metrics and kill criterion are written
to the ledger and hashed before the first run, and every run writes one row when it starts and one when it ends. A
result counts only if its registration came first and has not changed since. Because the start row is written before
any work, a run that never reported a result still shows up, so results cannot be chosen after the fact by leaving
runs out.

## 2. File format

A ledger is a UTF-8 JSONL file. Each non-blank line is one JSON object in canonical form: keys sorted by Unicode code
point, no whitespace, only `"`, `\` and control characters escaped, and floats written as Python's `repr` writes them
(shortest round-trip digits; exponent form below `1e-4` and from `1e16`, as in `1e-05` and `1e+16`). This is the output
of Python's `json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`, and the
Rust writer reproduces it byte for byte. Rows are only ever appended. Readers reject duplicate keys, `NaN` and
infinities, integers outside the signed 64-bit range, lone surrogates and nesting deeper than 64 levels.

Every row has `schema` (`"spyres-exp-ledger/1"`), `kind`, and `writer` (the program that wrote it, such as
`"spyres-next-lab 0.1.0"` or `"spyres.lab.ledger 0.1.0"`). Timestamps are UTC with microseconds,
`YYYY-MM-DDTHH:MM:SS.ffffffZ`; their fixed width makes string order equal to time order. Each kind has an exact key
set: a row with a missing or extra key is malformed.

### 2.1 `registration`

| Key | Type | Meaning |
| :-- | :-- | :-- |
| `experiment` | string | Experiment id, unique in the ledger |
| `hypothesis` | string | The claim the experiment tests |
| `arms` | array of `{name, description}` | The arms compared; at least one, names unique |
| `metrics` | array of `{name, description}` | The metrics recorded; at least one, names unique |
| `kill_criterion` | string | The result that stops this line of work |
| `author` | string | Who registered the experiment |
| `registered_at` | timestamp | Registration time |
| `hash` | 64 lowercase hex digits | SHA-256 of the hashed fields |

The hash is SHA-256 over the UTF-8 bytes of the canonical JSON of the object holding `schema`, `experiment`,
`hypothesis`, `arms`, `metrics`, `kill_criterion`, `author` and `registered_at` (not `kind`, `writer` or `hash`).
Text fields must not be blank.

### 2.2 `run_started`

| Key | Type | Meaning |
| :-- | :-- | :-- |
| `experiment` | string | Experiment id |
| `registration_hash` | 64 hex digits | Hash of the registration the run runs under |
| `run` | string | Run id, unique in the ledger |
| `arm` | string | Arm name |
| `started_at` | timestamp | Start time |
| `git_commit` | string or null | Commit of the code that runs, when known |
| `recipe` | any JSON value | Recipe or settings of the run |

### 2.3 `run_finished`

| Key | Type | Meaning |
| :-- | :-- | :-- |
| `experiment`, `registration_hash`, `run`, `arm` | as in the run start | Identify the run |
| `finished_at` | timestamp | End time |
| `exit_status` | `"ok"`, `"failed"`, `"timeout"` or `"killed"` | How the run ended |
| `cost` | object or null | Work counters keyed by counter name (such as `steps`, `tries`, `iterations`, `jacobians`), each a non-negative integer, or null when not measured. The map is open, so new counters need no schema change |
| `metrics` | object | Metric values keyed by registered metric name |

## 3. Validity rules

A reader first takes, for each experiment, the first `registration` row whose stored hash equals the hash of its
fields. It then judges every row in file order:

1. A registration whose stored hash does not match its fields is invalid, and so is any later registration of an
   experiment that already has one.
2. A run start is valid only if its experiment has a registration on an earlier line, stamped no later than
   `started_at`, whose hash equals `registration_hash`, and which lists the arm. A registration that comes later in the
   file or carries a later time is a late registration.
3. A run end is valid only if the run has a valid start with the same experiment, arm and hash, `finished_at` is not
   before `started_at`, no earlier end exists for the run, and every metric it reports is registered.
4. A run id used by a second start is invalid. A run with any invalid row is invalid as a whole.

The summary reports, per experiment in order of first appearance: whether it is registered, the valid runs started,
the valid runs finished, the runs with no result (started minus finished), and the invalid runs. Malformed lines and
rule violations are listed with their line numbers. Writers append run rows even when the run will be invalid, so that
the summary shows it.

## 4. Tools

The Rust library `spyres-next-lab` (module `ledger`) and the Python module `spyres.lab.ledger` both write and read the
format and apply the rules above. The Rust writer in `spyres-next-lab` lives on the lab branch (`lab/v030`) and is not yet present on `main`. The ledger path is `--ledger PATH`, else the `SPYRES_LAB_LEDGER` environment
variable, else `spyres-exp-ledger.jsonl` in the current directory. The command line is:

```bash
spyres-lab ledger register request.json    # or inline JSON; prints the hash
spyres-lab ledger summary [--ledger PATH]
spyres-lab ledger validate [--ledger PATH] # exit status 1 if any problem
```

A registration request holds exactly `experiment`, `hypothesis`, `arms`, `metrics`, `kill_criterion` and `author`; the
tool stamps `registered_at` and refuses an experiment id that already has a registration row.
