# Lab timing harness v1 (`spyres-lab-time/1`)

Status: design, v0.3.0 lab (`#2214`, part of `#2205`). This page describes how the lab times the frozen `mesa-26.4.1`
engine and the new `spyres` engine, as required for speed claims by [the `spyres` engine design](spyres-engine-v030.md)
(section 5.4). It records no results.

## 1. Two engines, two kinds of measurement

The frozen engine may not carry added counters, not even lab-only ones, because a changed frozen engine would move
the baseline every speed claim is measured against. It is therefore timed **from outside**, as a child process. The
`spyres` engine counts its own work (`CostCounters`, `spyres-next-num`) and is timed **in process**.

| | Frozen `mesa-26.4.1` engine | `spyres` engine |
| :-- | :-- | :-- |
| Command | `python -m spyres.lab.timing <suite> <case> --out-root DIR` | `spyres-lab time <recipe>` |
| Experiment id | `lab-time/mesa-26.4.1` | `lab-time/spyres` |
| Time | wall, user and system CPU of the child process tree | wall (`std::time::Instant`) |
| Memory | peak RSS (see 2.2), sampled tree RSS | `VmHWM`, reset before each repeat |
| Work | history-column totals, `show_times` timers | every `CostCounters` field, total and wasted |

Both register a fixed experiment in the [experiment ledger](experiment-ledger-v1.md) on first use and write a
`run_started` row before each run and a `run_finished` row after it. The registered hypothesis is the repeatability
requirement of `#2214`: the coefficient of variation (CV) of wall time over 3 repeats at a fixed thread count is below
5%.

## 2. The frozen engine

### 2.1 Running a series

For each requested thread count (1 or 4, the counts speed claims are made at) the harness runs a series of repeats:
3 by default for micro cases and windows (`--kind micro`, `--kind window`) and 1 for long canaries (`--kind long`), or
`--repeats N`. Each repeat:

1. takes a load snapshot and refuses to time, with exit status 3, if the machine is busy, unless `--allow-busy` is
   given; the snapshot is recorded either way;
2. writes the `run_started` row;
3. runs `<engine command> <suite> <case> --out <run dir> --numerics-mode strict [--max-steps N] [extra arguments]`
   with every thread variable (`RAYON_NUM_THREADS`, `OMP_NUM_THREADS` and the BLAS caps) pinned to the thread count;
4. reads the run's outputs and writes the `run_finished` row with the metrics and a cost map.

The engine command is `--engine-cmd`, else `$SPYRES_LAB_ENGINE_CMD`, else `spyres trace`. A window is a capped run
(`--max-steps`); arguments after `--` are passed to the engine unchanged. `--timeout-sec` kills the run's process group
and records `exit_status = "timeout"`.

### 2.2 What is measured

- **Load**: load averages, `MemAvailable`, and the CPU use of every other process over one second from
  `/proc/<pid>/stat`. The machine is busy when other processes use more than 1 core, the 1-minute load average exceeds
  half the CPU count, or less than 6 GiB is available (all adjustable).
- **Wall time**: from just before the child starts to just after `os.wait4` reaps it.
- **CPU time**: user and system time from the `rusage` of that `wait4` call, which covers the child and every
  descendant it waited for.
- **Peak RSS**: Linux folds the launcher's own address space into the child's `ru_maxrss`, because the child runs in
  the launcher's memory image until `exec`. `ru_maxrss` is used when it exceeds the launcher's own peak at launch, which holds
  for the frozen engine (gigabytes against tens of megabytes); otherwise the largest `VmHWM` sampled over the process
  tree every 0.1 s is used, a lower bound. `peak_rss_source` records which.
- **Engine timers**: the ported MESA `show_times` table (self-time per bucket such as `eos`, `net`, `matrix`), parsed
  from standard output when the case's inlist sets `first_model_for_timing`. The `timing` micro canary sets it
  upstream; enabling it elsewhere needs an inlist overlay, not a code change.
- **History columns**: from every history file outside `stage_logs/`, the number of rows (steps, since `spyres trace`
  records every step unless `--respect-intervals` is passed), the sum of `num_iters`, the last value of the cumulative
  `num_retries`, the mean and maximum of `num_zones`, and the zone-iterations `sum(num_zones * num_iters)`. The primary
  file (`LOGS/history.data`, else `binary_history.data`) supplies the ledger cost map: `steps`, `retries`,
  `iterations`, `zone_iterations`. The engine's `runtime (minutes), retries, steps` lines are kept as a cross-check.
- **Profile** (`--profile`): the run is wrapped in `samply record --save-only`; the profile stays in the run directory
  and the command is recorded. Profiled timings include the profiler's overhead and are not used for speed claims.

### 2.3 Records

`--json-out` writes the full `spyres-lab-time/1` record: host description (CPU model and count, memory, OS), git
commit, and per series the settings, every run with its metrics, any refusal, and the mean, sample standard deviation
and CV of wall time, CPU time and peak RSS over the runs that finished `ok`. `repeatable` is true when all requested
repeats finished and the wall-time CV is below 5%. `--md-out` writes a readable summary. Records and run directories
hold machine paths and stay local.

## 3. The `spyres` engine

`spyres-lab time noop` times the no-op recipe (`spyres_next_engine::noop`) in process; the toy star (`I0.11`) will be
the next recipe. Each repeat builds a fresh engine, takes `--steps` steps with the controller rejecting the first
`--rejections` tries, and records wall time, peak RSS and the counters. The cost map holds every `CostCounters` field
plus the same fields prefixed `wasted_` for the work done in tries that were not accepted.

The **wasted-work fraction** is the share of zone-iterations (zones touched, summed over Newton iterations, the cost
model's unit) spent in tries that were rejected by the controller, the event locator or a hook, or ended by a failed
solve. Work lost to an unrecoverable error is not counted. Wasted provider zones and burn substeps are in the
`wasted_` fields.

## 4. Not covered yet

- The CV below 5% acceptance check needs the frozen engine installed; it is run on the `timing` micro canary at 1 and
  4 threads.
- Component timers for binary, astero and RSP runs do not exist in the frozen engine (`show_times` covers the `star`
  loop only).
- The in-process command has no load check yet; its no-op runs are a counter smoke test, not a speed measurement.
