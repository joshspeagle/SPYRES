#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generated star-state capture for per-cell MESA 26.4.1 routines.

``replay_patch.py`` records a routine's explicit arguments. A core star
routine instead reads and writes the star state through ``s``; this module
captures that state around a call. For each routine named on the command
line (``<file>:<routine>``, a routine whose dummies start with ``s, k``):

1. ``state_sets.py`` computes the fields of ``s`` the routine reads and
   writes (transitively, from the source).
2. The routine is renamed ``fm_orig_<routine>`` and a wrapper with the
   original name and signature is added. The wrapper writes an entry
   record ``SIN_<ROUTINE>`` (every read field for cell ``k``, the scalars
   and controls it reads, and its explicit input arguments), calls the
   original, and writes an exit record ``SOUT_<ROUTINE>`` (every written
   field for cell ``k`` and its output arguments). A field used at
   neighbour cells is recorded once per offset (``x``, ``x@k-1``,
   ``x@k+1``, the index clamped to the array); a field indexed otherwise
   (``s% m(1)``, a loop index) is recorded for cells ``1..nz``
   (``x@col``); ``character`` scalars are hex tokens (``fm_put_h``);
   absent optional arguments are ``NA``. Entry records also hold every
   field the routine may write, whose exit value is the entry value on
   paths that leave it untouched. Entry records lead with
   ``ctx_nz`` (``s% nz``). Integer arrays read whole, such as ``chem_id``,
   go into ``SST_<ROUTINE>`` at the first call and again whenever
   ``s% species`` changes (a network change keeping the species count
   is not detected). Records share the context
   ``id model solver_iter k seq``; ``seq`` pairs an entry with its exit.
   ``state_map_overrides.toml`` ``[extra]`` adds fields the SPYRES
   counterpart reads in another representation; ``[surface_cell]``
   records at cell ``k`` fields a routine indexes by the literal cell 1
   only on its ``k == 1`` path.
3. With ``SPYRES_STATE_SNAP=<n>`` (and ``SPYRES_STATE_SNAP_SKIP=<m>``), the
   wrapper also snapshots every real, integer, logical and auto-diff
   component of ``s`` before and after calls ``m+1..m+n`` of each routine
   and writes one ``SNAPDIFF`` line per component whose bits changed, with
   the range of last-dimension indices that changed. This is the run-time
   check of the static write set; run it with ``OMP_NUM_THREADS=1``.
4. With ``SPYRES_STATE_ONLY=<FAM,...>`` only the listed routines record,
   so one overlay serves captures of rare routines without a zone filter.
5. ``unpack_residual_partials`` writes a ``LANES`` record for every
   residual it turns into Jacobian rows (the residual and the equation
   indices), for the census of auto-diff lanes SPYRES has no slot for
   (``lane_census.py``).

The writers reuse the unit, model window and zone filter of
``replay_patch.py`` (``SPYRES_REPLAY``, ``SPYRES_REPLAY_MODELS``,
``SPYRES_REPLAY_FIRST``, ``SPYRES_REPLAY_ZONES``), so that patch must be
applied to ``star_utils.f90`` first. Nothing here changes MESA arithmetic:
the wrapper only adds a call boundary and output.

Usage::

    python state_patch.py <overlay MESA root> --mesa-dir <pristine tree> \\
        --routine micro.f90:do_eos_for_cell [--spec-json spec.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import tomllib
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import state_sets  # noqa: E402

OVERRIDES = HERE / "state_map_overrides.toml"

MARKER = "SPYRES_STATE"
CONTEXT = "id:i model:i solver_iter:i k:i seq:i"
BUF_LEN = 2_097_152
SNAP_EXPORTS = "fm_state_snap_begin, fm_state_snap_end, fm_put_h, fm_state_on"
STAR_UTILS_PUBLIC_ANCHOR = (
    "      private\n      public :: eval_min_cell_collapse_time\n"
)
STAR_UTILS_END = "      end module star_utils\n"
# ``s% nz`` leads every entry record: the replay model takes MESA's size.
NZ_ENTRY: dict[str, Any] = {
    "name": "ctx_nz",
    "type": "i",
    "expr": "s% nz",
    "kind": "scalar",
}
# Equation indices recorded with each LANES record, so the tally can name
# the equation (``star_data_step_input.inc:77-86, 205``).
LANES_EQNS = (
    "i_dlnd_dt",
    "i_dv_dt",
    "i_du_dt",
    "i_equL",
    "i_dlnE_dt",
    "i_dlnR_dt",
    "i_dalpha_RTI_dt",
    "i_detrb_dt",
    "i_equ_Hp",
    "i_equ_w_div_wc",
    "i_j_rot",
)
UNPACK_ANCHOR = (
    "         d_dm1 = 0; d_d00 = 0; d_dp1 = 0\n"
    "         call unpack1(s% i_lnd, dlnd_m1, dlnd_00, dlnd_p1)\n"
)
PUT_NAMES = (
    "fm_replay_unit, fm_replay_zone_ok, fm_put_i, fm_put_l, "
    "fm_put_r, fm_put_v, fm_put_iv, fm_put_a, fm_put_s"
)


# ---------------------------------------------------------------------------
# Record layout
# ---------------------------------------------------------------------------


def _offsets(access: list[str]) -> list[int]:
    """Cell offsets of the ``cell±n`` access classes."""
    out = set()
    for a in access:
        if a == "cell":
            out.add(0)
        elif a.startswith("cell"):
            out.add(int(a[4:]))
    return sorted(out)


def _cell_kind(access: list[str], base: str, rank: int) -> str:
    """Record layout of a field from its access classes.

    ``scalar``; ``cell`` (one entry per cell offset ``k±n`` used);
    ``whole`` (an integer array such as ``chem_id``, once per run);
    ``column`` (every cell, per call: a real or logical field indexed by
    something other than ``k±n``, such as ``s% m(1)`` or a loop index).
    """
    acc = set(access)
    if acc <= {"scalar"}:
        return "scalar"
    rest = acc - {"whole", "other"}
    if acc <= {"whole"} and base == "integer":
        return "whole"
    if acc & {"whole", "other"}:
        return "column"
    if rest and all(a.startswith("cell") for a in rest):
        return "cell"
    return "unsupported:" + ",".join(sorted(acc))


def _slice(ref: str, rank: int, idx: str) -> tuple[str, str] | None:
    """``(type, expr)`` of the cell slice ``idx`` of a real array."""
    if rank == 1:
        return "r", f"{ref}({idx})"
    if rank == 2:
        return "v", f"{ref}(:,{idx})"
    if rank == 3:
        return "v", f"reshape({ref}(:,:,{idx}), [size({ref}(:,:,{idx}))])"
    return None


def field_entry(f: dict[str, Any]) -> dict[str, Any]:
    """Record layout of one touched field.

    Returns ``{"name", "type", "kind", "rank", "base", "pointer",
    "offsets"}`` plus ``expr`` (a Fortran expression in ``k``, with
    ``fm_kk`` standing for the clamped neighbour index when ``offsets``
    has more than ``0``); ``type`` is ``None`` for a field the writer cannot
    encode (with ``why``).
    """
    name, base, rank = f["name"], f["base"], f["rank"]
    kind = _cell_kind(f["access"], base, rank)
    ref = f"s% {name}"
    out: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "rank": rank,
        "base": base,
        "pointer": f["pointer"],
        "offsets": _offsets(f["access"]) if kind == "cell" else [0],
    }
    if kind.startswith("unsupported"):
        out.update(type=None, why=kind)
        return out
    if base == "character":
        if kind == "scalar":
            out.update(type="s", expr=ref)
        else:
            out.update(type=None, why=f"character {kind} rank {rank}")
        return out
    if base not in ("real", "integer", "logical", "ad"):
        out.update(type=None, why=f"type {base}")
        return out
    if kind == "scalar":
        out["type"] = {"real": "r", "integer": "i", "logical": "l"}.get(base)
        out["expr"] = ref
        if out["type"] is None:
            out.update(type=None, why=f"scalar {base}")
        return out
    if kind == "whole":
        if rank == 1:
            out.update(type="iv", expr=ref)
        else:
            out.update(type=None, why=f"whole {base} rank {rank}")
        return out
    if kind == "column":
        # Cells 1..nz only: arrays are allocated to nz_alloc >= nz.
        top = f"min(size({ref}, {rank}), s% nz)"
        lead = ":," * (rank - 1)
        cols = f"{ref}({lead}1:{top})"
        if base == "real":
            expr = cols if rank == 1 else f"reshape({cols}, [size({cols})])"
            out.update(type="v", expr=expr)
        elif base == "integer" and rank == 1:
            out.update(type="iv", expr=cols)
        else:
            out.update(type=None, why=f"column {base} rank {rank}")
        return out
    # per-cell slice; ``fm_kk`` is the cell index (k, or a neighbour)
    sl = _slice(ref, rank, "fm_kk") if base == "real" else None
    if sl:
        out.update(type=sl[0], expr=sl[1])
    elif base == "integer" and rank == 1:
        out.update(type="i", expr=f"{ref}(fm_kk)")
    elif base == "logical" and rank == 1:
        out.update(type="l", expr=f"{ref}(fm_kk)")
    elif base == "ad" and rank == 1:
        out.update(type="a", expr=f"{ref}(fm_kk)")
    else:
        out.update(type=None, why=f"cell {base} rank {rank}")
    return out


def cell_entries(e: dict[str, Any]) -> list[dict[str, Any]]:
    """One record entry per cell offset (``name``, ``name@k-1``, ...).

    A column field becomes ``name@col``. Neighbour indices are clamped to
    the array; the replay side hydrates a neighbour only when it exists.
    """
    if e["kind"] == "column":
        return [{**e, "name": e["name"] + "@col", "field": e["name"]}]
    if e["kind"] != "cell":
        return [{**e, "field": e["name"]}]
    out = []
    for o in e["offsets"]:
        tag = "" if o == 0 else f"@k{o:+d}"
        out.append({**e, "name": e["name"] + tag, "field": e["name"], "off": o})
    return out


def arg_entries(
    routine: state_sets.Routine,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Explicit dummies beyond ``s, k``: ``(inputs, outputs)`` record fields."""
    ins: list[dict[str, Any]] = []
    outs: list[dict[str, Any]] = []
    decl_of: dict[str, tuple[str, int]] = {}
    optional: set[str] = set()
    for _, stmt in routine.decls:
        d = state_sets._DECL.match(stmt)
        if d is None:
            continue
        typ = state_sets._base_of(
            state_sets.split_top(d.group(1) + d.group(2))[0]
        )
        attrs = d.group(2).lower()
        dm = re.search(r"dimension\s*\(([^)]*(?:\([^)]*\)[^)]*)*)\)", attrs)
        for item in state_sets.split_top(d.group(3)):
            nm = re.match(r"(\w+)\s*(\((.*)\))?", item.strip())
            if nm is None:
                continue
            dims = nm.group(3) if nm.group(2) else (dm.group(1) if dm else "")
            rank = len(state_sets.split_top(dims)) if dims else 0
            decl_of[nm.group(1).lower()] = (typ, rank)
            if re.search(r"\boptional\b", attrs):
                optional.add(nm.group(1).lower())
    for dummy in routine.dummies[2:]:
        typ, rank = decl_of[dummy]
        intent = routine.intents.get(dummy, "inout")
        if typ == "real" and rank == 0:
            ty, expr = "r", dummy
        elif typ == "real":
            ty, expr = (
                "v",
                dummy if rank == 1 else f"reshape({dummy}, [size({dummy})])",
            )
        elif typ == "integer" and rank == 0:
            ty, expr = "i", dummy
        elif typ == "integer" and rank == 1:
            ty, expr = "iv", dummy
        elif typ == "ad" and rank == 0:
            ty, expr = "a", dummy
        elif typ == "character" and rank == 0:
            ty, expr = "s", dummy
        elif typ == "logical" and rank == 0:
            ty, expr = "l", dummy
        else:
            raise SystemExit(
                f"{routine.name}: argument {dummy} ({typ} rank {rank})"
                " not supported"
            )
        e = {
            "name": f"arg_{dummy}",
            "type": ty,
            "expr": expr,
            "optional": dummy if dummy in optional else None,
        }
        if intent in ("in", "inout"):
            ins.append(e)
        if intent in ("out", "inout"):
            outs.append(e)
    return ins, outs


def add_extra_reads(
    reads: dict[str, Any],
    extra: list[str],
    fields: dict[str, state_sets.Field],
) -> None:
    """Adds ``field@k±n`` (or scalar ``field``) entries the SPYRES
    counterpart needs to ``reads``.

    A counterpart may read a quantity in another representation than MESA
    (``exp(lnd_start)`` where MESA reads ``rho_start``); the field it reads
    is then captured too (``state_map_overrides.toml`` ``[extra]``).
    """
    for item in extra:
        name, _, at = item.partition("@")
        f = fields.get(name.lower())
        if f is None:
            raise SystemExit(f"[extra] {item}: no star_info field {name}")
        if f.rank == 0:
            if at:
                raise SystemExit(f"[extra] {item}: a scalar has no cell")
            acc = "scalar"
        else:
            off = state_sets.cell_offset(at or "k")
            if off is None:
                raise SystemExit(f"[extra] {item}: cell must be k or k+-n")
            acc = "cell" if off == 0 else f"cell{off:+d}"
        entry = reads.setdefault(
            f.name,
            {
                "name": f.name,
                "base": f.base,
                "rank": f.rank,
                "pointer": f.pointer,
                "dims": f.dims,
                "access": [],
                "subscripts": [],
            },
        )
        entry["access"] = sorted(set(entry["access"]) | {acc})


def surface_cell(
    touched: dict[str, Any], names: list[str], routine: str
) -> None:
    """Records ``names`` at cell ``k`` only, not as whole columns.

    A routine may index a field by the literal ``1`` on a path taken only
    at ``k == 1`` (``set_RSP_Lsurf_BC`` from ``do1_dlnT_dm_eqn``); cell
    ``k`` is then the cell it touches. Every non-``k`` subscript must be
    the literal cell ``1`` (or ``1±1``), else this raises.
    """
    for kind in ("reads", "writes"):
        for name in names:
            f = touched[kind].get(name)
            if f is None or "other" not in f["access"]:
                continue
            for sub in f["subscripts"]:
                cell = sub.split(",")[-1].strip()
                if "k" not in cell and cell not in ("1", "1+1", "1-1"):
                    raise SystemExit(
                        f"[surface_cell] {routine}.{name}: subscript {sub}"
                    )
            f["access"] = [a for a in f["access"] if a != "other"]


def build_spec(mesa_dir: pathlib.Path, routines: list[str]) -> dict[str, Any]:
    """Record specification of every routine (also the Rust side's input)."""
    overrides = tomllib.loads(OVERRIDES.read_text(encoding="utf-8"))
    extra: dict[str, list[str]] = overrides.get("extra", {})
    surface: dict[str, list[str]] = overrides.get("surface_cell", {})
    index = state_sets.Index(mesa_dir)
    fields = state_sets.parse_star_info(mesa_dir)
    spec: dict[str, Any] = {
        "marker": MARKER,
        "context": CONTEXT,
        "routines": {},
    }
    for r in routines:
        file, name = r.split(":")
        routine = index.get(file, name)
        if routine.dummies[:2] != ["s", "k"]:
            raise SystemExit(
                f"{r}: dummies {routine.dummies} do not start with s, k"
            )
        ts = state_sets.touched_set(mesa_dir, r, index, fields)
        add_extra_reads(ts["reads"], extra.get(name, []), fields)
        surface_cell(ts, surface.get(name, []), name)
        reads = [field_entry(f) for f in ts["reads"].values()]
        writes = [field_entry(f) for f in ts["writes"].values()]
        a_in, a_out = arg_entries(routine)
        fam = name.upper()
        ins = [
            c
            for e in reads
            if e["type"] and e["kind"] != "whole"
            for c in cell_entries(e)
        ]
        outs = [
            c
            for e in writes
            if e["type"] and e["kind"] != "whole"
            for c in cell_entries(e)
        ]
        # Written fields go into the entry record too: a routine may leave
        # one untouched on some paths (set_no_mixing in do1_mlt_2 skips
        # mlt_gradT), and its exit value is then the entry value.
        seen = {c["name"] for c in ins}
        ins += [c for c in outs if c["name"] not in seen]
        spec["routines"][fam] = {
            "file": file,
            "routine": name,
            "line": routine.line,
            "in": [NZ_ENTRY, *ins, *a_in],
            "static": [e for e in reads if e["type"] and e["kind"] == "whole"],
            "out": outs + a_out,
            "not_captured": sorted(
                {
                    f"{e['name']} ({e['why']})"
                    for e in reads + writes
                    if not e["type"]
                }
                | {
                    f"{e['name']} (whole-array write)"
                    for e in writes
                    if e["type"] and e["kind"] == "whole"
                }
            ),
            "touched": ts,
        }
    return spec


# ---------------------------------------------------------------------------
# Fortran generation
# ---------------------------------------------------------------------------


def _schema(
    tag: str, entries: list[dict[str, Any]], context: str = CONTEXT
) -> str:
    toks = context.split() + [f"{e['name']}:{e['type']}" for e in entries]
    line = f"SCHEMA {tag} " + " ".join(toks)
    # Fortran string literal, split into continuation chunks.
    chunks = [line[i : i + 60] for i in range(0, len(line), 60)]
    return " // &\n               ".join(f"'{c}'" for c in chunks)


def _put(e: dict[str, Any], indent: str) -> str:
    enc = "h" if e["type"] == "s" else e["type"]
    put = f"call fm_put_{enc}(buf, n, {e['expr']})"
    ref = f"s% {e.get('field', e['name'])}"
    if e.get("kind") == "cell":
        # Neighbour index, clamped to the array (replay skips it when the
        # neighbour does not exist).
        o = e.get("off", 0)
        kk = "k" if o == 0 else f"k{o:+d}"
        put = (
            f"fm_kk = min(max({kk}, 1), size({ref}, {e['rank']}))\n"
            f"{indent}   {put}"
            if e.get("pointer")
            else f"fm_kk = min(max({kk}, 1), size({ref}, {e['rank']}))\n"
            f"{indent}{put}"
        )
    if e.get("optional"):
        # An absent optional argument is recorded as NA.
        return "\n".join(
            [
                f"{indent}if (present({e['optional']})) then",
                f"{indent}   {put}",
                f"{indent}else",
                f"{indent}   call fm_put_s(buf, n, 'NA')",
                f"{indent}end if",
            ]
        )
    if not e.get("pointer"):
        return indent + put
    na = "call fm_put_s(buf, n, 'NA')"
    lines = [f"{indent}if (associated({ref})) then"]
    if e.get("kind") == "cell":
        rank = e["rank"]
        lines += [
            f"{indent}   if (size({ref}, {rank}) >= k) then",
            f"{indent}      {put}",
            f"{indent}   else",
            f"{indent}      {na}",
            f"{indent}   end if",
        ]
    else:
        lines.append(f"{indent}   {put}")
    lines += [f"{indent}else", f"{indent}   {na}", f"{indent}end if"]
    return "\n".join(lines)


def _dummy_decls(routine: state_sets.Routine, as_input: bool) -> list[str]:
    """Declarations of the routine's dummies (only), optionally intent(in)."""
    out: list[str] = []
    dummies = set(routine.dummies)
    for _, stmt in routine.decls:
        d = state_sets._DECL.match(stmt)
        if d is None:
            continue
        items = [
            i
            for i in state_sets.split_top(d.group(3))
            if "".join(re.findall(r"^\w+", i.strip())).lower() in dummies
        ]
        if not items:
            continue
        head = d.group(1) + d.group(2)
        if as_input:
            head = re.sub(
                r"intent\s*\(\s*(in\s*out|inout|out)\s*\)",
                "intent(in)",
                head,
                flags=re.I,
            )
        out.append(f"      {head.strip()} :: {', '.join(items)}")
    return out


def render_writer(
    fam: str, r: dict[str, Any], routine: state_sets.Routine
) -> str:
    """The entry/exit/static writer ``fm_state_<routine>``."""
    name = routine.name
    args = ", ".join(routine.dummies)
    lines = [
        f"   subroutine fm_state_{name}(phase, seq, {args})",
        f"      ! {MARKER}: writes SIN_/SOUT_/SST_{fam} records; output only.",
        *(
            []
            if routine.file.endswith("star_utils.f90")
            else [
                f"      use star_utils, only: {PUT_NAMES}, fm_put_h, "
                "fm_state_on"
            ]
        ),
        *[f"      {u}" for u in routine.uses],
        "      integer, intent(in) :: phase",
        "      integer, intent(inout) :: seq",
        *_dummy_decls(routine, as_input=True),
        f"      character(len={BUF_LEN}), save :: buf",
        "      integer :: n, u, fm_kk",
        "      integer, save :: counter = 0",
        "      logical, save :: schema_written = .false.",
        "      integer, save :: sst_species = -1",
        "!$omp critical (fm_replay)",
        "      u = fm_replay_unit(s)",
        "      if (phase == 0) seq = 0",
        "      if (u /= 0 .and. fm_replay_zone_ok(k)) then",
        f"       if (fm_state_on('{fam}')) then",
        "         if (.not. schema_written) then",
        "            schema_written = .true.",
        f"            write(u, '(A)') {_schema('SIN_' + fam, r['in'])}",
        f"            write(u, '(A)') {_schema('SOUT_' + fam, r['out'])}",
        "            write(u, '(A)') "
        + _schema("SST_" + fam, r["static"], "id:i"),
        "         end if",
        "         ! Again whenever the network changes (change_net mid-run).",
        "         if (s% species /= sst_species) then",
        "            sst_species = s% species",
        f"            buf(1:{len('SST_' + fam)}) = 'SST_{fam}'",
        f"            n = {len('SST_' + fam)}",
        "            call fm_put_i(buf, n, s% id)",
        *[_put(e, "            ") for e in r["static"]],
        "            write(u, '(A)') buf(1:n)",
        "         end if",
        "         if (phase == 0) then",
        "            counter = counter + 1",
        "            seq = counter",
        f"            buf(1:{len('SIN_' + fam)}) = 'SIN_{fam}'",
        f"            n = {len('SIN_' + fam)}",
    ]
    ctx = [
        "call fm_put_i(buf, n, s% id)",
        "call fm_put_i(buf, n, s% model_number)",
        "call fm_put_i(buf, n, s% solver_iter)",
        "call fm_put_i(buf, n, k)",
        "call fm_put_i(buf, n, seq)",
    ]
    lines += [f"            {c}" for c in ctx]
    lines += [_put(e, "            ") for e in r["in"]]
    lines += [
        "            write(u, '(A)') buf(1:n)",
        "         else if (seq > 0) then",
        f"            buf(1:{len('SOUT_' + fam)}) = 'SOUT_{fam}'",
        f"            n = {len('SOUT_' + fam)}",
    ]
    lines += [f"            {c}" for c in ctx]
    lines += [_put(e, "            ") for e in r["out"]]
    lines += [
        "            write(u, '(A)') buf(1:n)",
        "         end if",
        "       end if",
        "      end if",
        "!$omp end critical (fm_replay)",
        f"   end subroutine fm_state_{name}",
        "",
    ]
    return "\n".join(lines)


def render_wrapper(fam: str, routine: state_sets.Routine) -> str:
    """Wrapper with the original name: entry record, call, exit record."""
    name = routine.name
    args = ", ".join(routine.dummies)
    return "\n".join(
        [
            f"   subroutine {name}({args})",
            f"      ! {MARKER}: capture wrapper of fm_orig_{name};"
            " no arithmetic.",
            *(
                []
                if routine.file.endswith("star_utils.f90")
                else [f"      use star_utils, only: {SNAP_EXPORTS}"]
            ),
            *[f"      {u}" for u in routine.uses],
            *_dummy_decls(routine, as_input=False),
            "      integer :: fm_seq",
            "      logical :: fm_snap",
            f"      call fm_state_{name}(0, fm_seq, {args})",
            f"      fm_snap = fm_state_snap_begin(s, '{fam}')",
            f"      call fm_orig_{name}({args})",
            f"      if (fm_snap) call fm_state_snap_end(s, k, fm_seq, '{fam}')",
            f"      call fm_state_{name}(1, fm_seq, {args})",
            f"   end subroutine {name}",
            "",
        ]
    )


def patch_routine_file(
    text: str, specs: list[tuple[str, dict[str, Any], state_sets.Routine]]
) -> str:
    """Renames each routine and appends its wrapper and writer."""
    added = ""
    for fam, r, routine in specs:
        name = routine.name
        head = re.compile(rf"^(\s*)subroutine\s+{name}\s*\(", re.I | re.M)
        if len(head.findall(text)) != 1:
            raise SystemExit(
                f"{name}: header found {len(head.findall(text))} times"
            )
        text = head.sub(rf"\1subroutine fm_orig_{name}(", text)
        end = re.compile(rf"^(\s*)end\s+subroutine\s+{name}\s*$", re.I | re.M)
        if len(end.findall(text)) != 1:
            raise SystemExit(
                f"{name}: end found {len(end.findall(text))} times"
            )
        text = end.sub(rf"\1end subroutine fm_orig_{name}", text)
        added += (
            "\n"
            + render_wrapper(fam, routine)
            + "\n"
            + render_writer(fam, r, routine)
        )
    mend = re.compile(r"^\s*end\s+module\s+\w+\s*$", re.I | re.M)
    matches = list(mend.finditer(text))
    if len(matches) != 1:
        raise SystemExit("end module not found once")
    pos = matches[0].start()
    banner = (
        f"\n   ! Added by the {MARKER} overlay: capture only,"
        " no arithmetic of MESA.\n"
    )
    return text[:pos] + banner + added + text[pos:]


# ---------------------------------------------------------------------------
# Snapshot of the whole star state (run-time check of the write set)
# ---------------------------------------------------------------------------


def _snap_bits(f: state_sets.Field) -> str | None:
    """Fortran expression of a field's bits as an integer(8) vector."""
    ref = f"s% {f.name}"
    if f.base == "real":
        return (
            f"[transfer({ref}, 0_8)]"
            if f.rank == 0
            else f"transfer({ref}, 0_8, size({ref}))"
        )
    if f.base == "integer":
        return (
            f"[int({ref}, 8)]"
            if f.rank == 0
            else f"reshape(int({ref}, 8), [size({ref})])"
        )
    if f.base == "logical":
        if f.rank == 0:
            return f"[merge(1_8, 0_8, {ref})]"
        return f"reshape(merge(1_8, 0_8, {ref}), [size({ref})])"
    if f.base == "ad" and f.rank == 1:
        return f"transfer({ref}, 0_8, 34*size({ref}))"
    return None


def render_snapshot(fields: dict[str, state_sets.Field]) -> tuple[str, int]:
    """``fm_state_snap_*`` routines walking every encodable component."""
    walk: list[str] = []
    count = 0
    for f in sorted(fields.values(), key=lambda x: x.name.lower()):
        bits = _snap_bits(f)
        if bits is None:
            continue
        ref = f"s% {f.name}"
        if f.rank == 0:
            per = "0"
        elif f.base == "ad":
            per = "34"
        else:
            per = f"size({ref})/size({ref}, {f.rank})"
        call = (
            f"call fm_snap_one(slot, mode, '{f.name}', {bits}, {per}, &\n"
            "            p, nf, k, u, tag, seq)"
        )
        if f.pointer:
            fn = "allocated" if f.allocatable else "associated"
            walk.append(
                f"      if ({fn}({ref})) then\n         {call}\n      else\n"
                f"         nf = nf + 1\n      end if"
            )
        else:
            walk.append(f"      {call}")
        count += 1
    code = f"""
   ! Added by the {MARKER} overlay: a character value as one token,
   ! ``h`` followed by two hex digits per character of trim(x).
   subroutine fm_put_h(buf, n, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: x
      integer :: i
      buf(n+1:n+2) = ' h'
      n = n + 2
      do i = 1, len_trim(x)
         write(buf(n+1:n+2), '(Z2.2)') ichar(x(i:i))
         n = n + 2
      end do
   end subroutine fm_put_h


   ! Added by the {MARKER} overlay: snapshot of the star state around a
   ! wrapped call (SPYRES_STATE_SNAP); output only, no arithmetic of MESA.
   subroutine fm_snap_one(slot, mode, name, bits, per, p, nf, k, u, tag, seq)
      integer, intent(in) :: slot, mode, per, k, u, seq
      character(len=*), intent(in) :: name, tag
      integer(8), intent(in) :: bits(:)
      integer, intent(inout) :: p, nf
      integer :: i, nchg, lo, hi, sl
      nf = nf + 1
      select case (mode)
      case (0)
         p = p + size(bits)
      case (1)
         fm_snaps(slot)% len(nf) = size(bits)
         fm_snaps(slot)% buf(p+1:p+size(bits)) = bits
         p = p + size(bits)
      case (2)
         if (fm_snaps(slot)% len(nf) /= size(bits)) then
            write(u, '(A,1X,A,1X,I0,1X,I0,1X,A,1X,A)') &
               'SNAPDIFF', tag, seq, k, name, 'resized'
            if (fm_snaps(slot)% len(nf) >= 0) p = p + fm_snaps(slot)% len(nf)
            return
         end if
         nchg = 0
         lo = huge(1)
         hi = -huge(1)
         do i = 1, size(bits)
            if (bits(i) /= fm_snaps(slot)% buf(p+i)) then
               nchg = nchg + 1
               if (per > 0) then
                  sl = (i-1)/per + 1
               else
                  sl = 0
               end if
               lo = min(lo, sl)
               hi = max(hi, sl)
            end if
         end do
         if (nchg > 0) write(u, '(A,1X,A,1X,I0,1X,I0,1X,A,1X,I0,1X,I0,1X,I0)') &
            'SNAPDIFF', tag, seq, k, name, nchg, lo, hi
         p = p + size(bits)
      end select
   end subroutine fm_snap_one


   subroutine fm_snap_walk(s, slot, mode, k, u, tag, seq, p, nf)
      type (star_info), pointer :: s
      integer, intent(in) :: slot, mode, k, u, seq
      character(len=*), intent(in) :: tag
      integer, intent(out) :: p, nf
      p = 0
      nf = 0
{chr(10).join(walk)}
   end subroutine fm_snap_walk


   integer function fm_snap_slot(tag) result(i)
      ! Index of tag in the snapshot table (added on first use), or 0.
      character(len=*), intent(in) :: tag
      do i = 1, fm_snap_ntags
         if (fm_snap_tags(i) == tag) return
      end do
      if (fm_snap_ntags < size(fm_snap_tags)) then
         fm_snap_ntags = fm_snap_ntags + 1
         fm_snap_tags(fm_snap_ntags) = tag
         i = fm_snap_ntags
      else
         i = 0
      end if
   end function fm_snap_slot


   logical function fm_state_on(tag) result(on)
      ! False when {MARKER}_ONLY lists families and tag is not one of them;
      ! called under the fm_replay lock, so the first-call read is safe.
      character(len=*), intent(in) :: tag
      character(len=1024), save :: only = ''
      logical, save :: init = .false.
      integer :: st
      if (.not. init) then
         init = .true.
         call get_environment_variable('{MARKER}_ONLY', only, status=st)
         if (st /= 0) only = ''
      end if
      on = len_trim(only) == 0 .or. &
         index(',' // trim(only) // ',', ',' // tag // ',') > 0
   end function fm_state_on


   logical function fm_state_snap_begin(s, tag) result(on)
      ! True, after taking a snapshot of s into the slot of tag, for calls
      ! SKIP+1..SKIP+N of tag (each tag has its own slot, so wrapped
      ! routines may nest).
      type (star_info), pointer :: s
      character(len=*), intent(in) :: tag
      integer, save :: nmax = -1, nskip = 0
      integer, save :: seen(16) = 0
      character(len=64) :: env
      integer :: st, i, p, nf, u
      on = .false.
!$omp critical (fm_replay)
      if (nmax < 0) then
         nmax = 0
         call get_environment_variable('{MARKER}_SNAP', env, status=st)
         if (st == 0 .and. len_trim(env) > 0) read(env, *) nmax
         call get_environment_variable('{MARKER}_SNAP_SKIP', env, status=st)
         if (st == 0 .and. len_trim(env) > 0) read(env, *) nskip
      end if
      u = 0
      if (nmax > 0) u = fm_replay_unit(s)
      if (u /= 0) then
         i = fm_snap_slot(tag)
         if (i > 0) then
            seen(i) = seen(i) + 1
            if (seen(i) > nskip .and. seen(i) <= nskip + nmax) then
               on = .true.
               call fm_snap_walk(s, i, 0, 0, u, tag, 0, p, nf)
               if (allocated(fm_snaps(i)% buf)) deallocate(fm_snaps(i)% buf)
               if (allocated(fm_snaps(i)% len)) deallocate(fm_snaps(i)% len)
               allocate(fm_snaps(i)% buf(p), fm_snaps(i)% len(nf))
               fm_snaps(i)% len = -1
               call fm_snap_walk(s, i, 1, 0, u, tag, 0, p, nf)
            end if
         end if
      end if
!$omp end critical (fm_replay)
   end function fm_state_snap_begin


   subroutine fm_state_snap_end(s, k, seq, tag)
      type (star_info), pointer :: s
      integer, intent(in) :: k, seq
      character(len=*), intent(in) :: tag
      integer :: p, nf, u
!$omp critical (fm_replay)
      u = fm_replay_unit(s)
      if (u /= 0) then
         write(u, '(A,1X,A,1X,I0,1X,I0,1X,I0,1X,I0)') &
            'SNAPBEGIN', tag, seq, k, s% model_number, s% solver_iter
         call fm_snap_walk(s, fm_snap_slot(tag), 2, k, u, tag, seq, p, nf)
         write(u, '(A,1X,A,1X,I0,1X,I0)') 'SNAPEND', tag, seq, nf
      end if
!$omp end critical (fm_replay)
   end subroutine fm_state_snap_end

"""
    return code, count


def patch_star_utils(
    text: str, fields: dict[str, state_sets.Field]
) -> tuple[str, int]:
    """Adds the snapshot routines and their storage to ``star_utils.f90``."""
    if MARKER + " overlay" in text:
        raise SystemExit("star_utils.f90 already carries the state patch")
    if STAR_UTILS_PUBLIC_ANCHOR not in text:
        raise SystemExit("star_utils.f90: public anchor missing")
    text = text.replace(
        STAR_UTILS_PUBLIC_ANCHOR,
        STAR_UTILS_PUBLIC_ANCHOR
        + f"      public :: {SNAP_EXPORTS}\n"
        + "      type fm_snap_t\n"
        + "         integer(8), allocatable :: buf(:)\n"
        + "         integer, allocatable :: len(:)\n"
        + "      end type fm_snap_t\n"
        + "      type(fm_snap_t), save :: fm_snaps(16)\n"
        + "      character(len=64), save :: fm_snap_tags(16)\n"
        + "      integer, save :: fm_snap_ntags = 0\n",
        1,
    )
    code, count = render_snapshot(fields)
    if text.count(STAR_UTILS_END) != 1:
        raise SystemExit("star_utils.f90: end module anchor")
    if text.count(UNPACK_ANCHOR) != 1:
        raise SystemExit("star_utils.f90: unpack_residual_partials anchor")
    text = text.replace(
        UNPACK_ANCHOR,
        "         call fm_lane_census(s, k, i_eqn, residual)\n" + UNPACK_ANCHOR,
    )
    code += render_lane_census()
    return text.replace(STAR_UTILS_END, code + STAR_UTILS_END), count


def render_lane_census() -> str:
    """``fm_lane_census``: one ``LANES`` record per residual unpacked.

    ``unpack_residual_partials`` turns an equation's auto-diff residual into
    Jacobian rows; it reads the ``jrot`` lanes only when ``i_j_rot /= 0``
    and never the ``xtra`` lanes (``star_utils.f90:1617-1670``). The record
    holds the residual (``fm_put_a`` writes every nonzero lane) and the
    equation indices, so a tally shows how often a lane outside SPYRES's
    24 auto-diff slots is nonzero where the Jacobian is formed. Same unit,
    model window and zone filter as the state records; ``SPYRES_STATE_ONLY``
    selects it as ``LANES``.
    """
    ctx = "id:i model:i solver_iter:i k:i i_eqn:i"
    schema = _schema(
        "LANES",
        [{"name": n, "type": "i"} for n in LANES_EQNS]
        + [{"name": "residual", "type": "a"}],
        ctx,
    )
    puts = "\n".join(
        f"            call fm_put_i(buf, n, s% {e})"
        for e in ("id", "model_number", "solver_iter")
    )
    eqns = "\n".join(
        f"            call fm_put_i(buf, n, s% {e})" for e in LANES_EQNS
    )
    return f"""
   subroutine fm_lane_census(s, k, i_eqn, residual)
      ! {MARKER}: writes a LANES record; output only.
      type (star_info), pointer :: s
      integer, intent(in) :: k, i_eqn
      type(auto_diff_real_star_order1), intent(in) :: residual
      character(len=4096) :: buf
      integer :: n, u
      logical, save :: schema_written = .false.
!$omp critical (fm_replay)
      u = fm_replay_unit(s)
      if (u /= 0 .and. fm_replay_zone_ok(k)) then
         if (fm_state_on('LANES')) then
            if (.not. schema_written) then
               schema_written = .true.
               write(u, '(A)') {schema}
            end if
            buf(1:5) = 'LANES'
            n = 5
{puts}
            call fm_put_i(buf, n, k)
            call fm_put_i(buf, n, i_eqn)
{eqns}
            call fm_put_a(buf, n, residual)
            write(u, '(A)') buf(1:n)
         end if
      end if
!$omp end critical (fm_replay)
   end subroutine fm_lane_census

"""


def patch_overlay(
    overlay: pathlib.Path, mesa_dir: pathlib.Path, routines: list[str]
) -> dict[str, Any]:
    """Applies the state capture to ``overlay`` (after ``replay_patch``)."""
    spec = build_spec(mesa_dir, routines)
    index = state_sets.Index(mesa_dir)
    fields = state_sets.parse_star_info(mesa_dir)
    su = overlay / "star" / "private" / "star_utils.f90"
    su_text, nsnap = patch_star_utils(su.read_text(encoding="utf-8"), fields)
    su.write_text(su_text, encoding="utf-8")
    spec["snapshot_fields"] = nsnap
    by_file: dict[
        str, list[tuple[str, dict[str, Any], state_sets.Routine]]
    ] = {}
    for fam, r in spec["routines"].items():
        routine = index.get(r["file"], r["routine"])
        by_file.setdefault(r["file"], []).append((fam, r, routine))
    for file, items in by_file.items():
        path = overlay / "star" / "private" / file
        path.write_text(
            patch_routine_file(path.read_text(encoding="utf-8"), items),
            encoding="utf-8",
        )
    return spec


def check_snapshots(
    capture: pathlib.Path, spec: dict[str, Any]
) -> dict[str, Any]:
    """Compares ``SNAPDIFF`` lines of a capture with the static write sets.

    Returns, per routine: snapshot calls seen, fields MESA changed that the
    static write set lacks (``missing``: the analysis is wrong), fields
    changed outside the cells the exit record covers (``k`` and recorded
    neighbours; ``outside_k``), and static writes never seen
    to change (``static_only``: a superset entry, or a write of an unchanged
    value).
    """
    # Cells each routine's exit record covers, per written field.
    spans: dict[str, dict[str, tuple[int, int] | str]] = {}
    for fam, r in spec["routines"].items():
        for e in r["out"]:
            f = e.get("field", e["name"]).lower()
            if e.get("kind") == "column":
                spans.setdefault(fam, {})[f] = "col"
            elif e.get("kind") == "cell":
                o = e.get("off", 0)
                cur = spans.setdefault(fam, {}).get(f, (o, o))
                if isinstance(cur, tuple):
                    spans[fam][f] = (min(cur[0], o), max(cur[1], o))
    changed: dict[str, dict[str, set[str]]] = {}
    calls: dict[str, int] = {}
    outside: dict[str, set[str]] = {}
    with capture.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("SNAPBEGIN"):
                tag = line.split()[1]
                calls[tag] = calls.get(tag, 0) + 1
            elif line.startswith("SNAPDIFF"):
                tok = line.split()
                tag, k, name = tok[1], int(tok[3]), tok[4]
                changed.setdefault(tag, {}).setdefault(name, set())
                if tok[5] == "resized":
                    outside.setdefault(tag, set()).add(f"{name} (resized)")
                    continue
                lo, hi = int(tok[6]), int(tok[7])
                span = spans.get(tag, {}).get(name.lower())
                if (lo, hi) == (0, 0) or span == "col":
                    continue
                o_lo, o_hi = span if isinstance(span, tuple) else (0, 0)
                if not (k + o_lo <= lo and hi <= k + o_hi):
                    outside.setdefault(tag, set()).add(
                        f"{name} [{lo}..{hi}] k={k}"
                    )
    out: dict[str, Any] = {}
    for fam, r in spec["routines"].items():
        static_w = {n.lower() for n in r["touched"]["writes"]}
        seen = {n.lower(): n for n in changed.get(fam, {})}
        out[fam] = {
            "snapshot_calls": calls.get(fam, 0),
            "changed": len(seen),
            "missing": sorted(seen[n] for n in seen if n not in static_w),
            "outside_k": sorted(outside.get(fam, set())),
            "static_only": sorted(
                r["touched"]["writes"][n]["name"]
                if n in r["touched"]["writes"]
                else n
                for n in r["touched"]["writes"]
                if n.lower() not in seen
            ),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("overlay", type=pathlib.Path, nargs="?")
    p.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    p.add_argument("--routine", action="append", required=True)
    p.add_argument("--spec-json", type=pathlib.Path, default=None)
    p.add_argument(
        "--check-snap",
        type=pathlib.Path,
        default=None,
        help="Capture with SNAPDIFF lines to check against the write sets.",
    )
    args = p.parse_args(argv)
    if args.check_snap is not None:
        spec = build_spec(args.mesa_dir, args.routine)
        print(json.dumps(check_snapshots(args.check_snap, spec), indent=1))
        return
    if args.overlay is None:
        spec = build_spec(args.mesa_dir, args.routine)
    else:
        spec = patch_overlay(args.overlay, args.mesa_dir, args.routine)
    for fam, r in spec["routines"].items():
        print(
            f"{fam}: in {len(r['in'])}, static {len(r['static'])}, "
            f"out {len(r['out'])}; "
            f"not captured {r['not_captured']}"
        )
    if args.spec_json:
        args.spec_json.write_text(json.dumps(spec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
