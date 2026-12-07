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
   field for cell ``k`` and its output arguments). Whole-array reads such as
   ``chem_id`` go once per run into ``SST_<ROUTINE>``. Records share the
   context ``id model solver_iter k seq``; ``seq`` pairs an entry with its
   exit.
3. With ``SPYRES_STATE_SNAP=<n>`` (and ``SPYRES_STATE_SNAP_SKIP=<m>``), the
   wrapper also snapshots every real, integer, logical and auto-diff
   component of ``s`` before and after calls ``m+1..m+n`` of each routine
   and writes one ``SNAPDIFF`` line per component whose bits changed, with
   the range of last-dimension indices that changed. This is the run-time
   check of the static write set; run it with ``OMP_NUM_THREADS=1``.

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
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import state_sets  # noqa: E402

MARKER = "SPYRES_STATE"
CONTEXT = "id:i model:i solver_iter:i k:i seq:i"
BUF_LEN = 2_097_152
SNAP_EXPORTS = "fm_state_snap_begin, fm_state_snap_end"
STAR_UTILS_PUBLIC_ANCHOR = (
    "      private\n      public :: eval_min_cell_collapse_time\n"
)
STAR_UTILS_END = "      end module star_utils\n"
PUT_NAMES = (
    "fm_replay_unit, fm_replay_zone_ok, fm_put_i, fm_put_l, "
    "fm_put_r, fm_put_v, fm_put_iv, fm_put_a, fm_put_s"
)


# ---------------------------------------------------------------------------
# Record layout
# ---------------------------------------------------------------------------


def _cell_kind(access: list[str]) -> str:
    """Single access class of a field, or raises for unsupported mixes."""
    acc = set(access) - {"cell-elem"} | (
        {"cell"} if "cell-elem" in access else set()
    )
    if acc <= {"scalar"}:
        return "scalar"
    if acc <= {"cell"}:
        return "cell"
    if acc <= {"whole"}:
        return "whole"
    if acc <= {"cell", "whole"}:
        return "whole"
    return "unsupported:" + ",".join(sorted(acc))


def field_entry(f: dict[str, Any]) -> dict[str, Any]:
    """Record type and Fortran expression of one touched field.

    Returns ``{"name", "type", "kind", "expr", "guard", "rank"}``; ``type``
    is ``None`` for a field the writer cannot encode (with ``why``).
    """
    name, base, rank = f["name"], f["base"], f["rank"]
    kind = _cell_kind(f["access"])
    ref = f"s% {name}"
    out: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "rank": rank,
        "base": base,
        "pointer": f["pointer"],
    }
    if kind.startswith("unsupported"):
        out.update(type=None, why=kind)
        return out
    if base == "character":
        out.update(type=None, why="character")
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
        if base == "integer" and rank == 1:
            out.update(type="iv", expr=ref)
        elif base == "real" and rank == 1:
            out.update(type="v", expr=ref)
        else:
            out.update(type=None, why=f"whole {base} rank {rank}")
        return out
    # per-cell slice
    if base == "real" and rank == 1:
        out.update(type="r", expr=f"{ref}(k)")
    elif base == "real" and rank == 2:
        out.update(type="v", expr=f"{ref}(:,k)")
    elif base == "real" and rank == 3:
        out.update(
            type="v", expr=f"reshape({ref}(:,:,k), [size({ref}(:,:,k))])"
        )
    elif base == "integer" and rank == 1:
        out.update(type="i", expr=f"{ref}(k)")
    elif base == "logical" and rank == 1:
        out.update(type="l", expr=f"{ref}(k)")
    elif base == "ad" and rank == 1:
        out.update(type="a", expr=f"{ref}(k)")
    else:
        out.update(type=None, why=f"cell {base} rank {rank}")
    return out


def arg_entries(
    routine: state_sets.Routine,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Explicit dummies beyond ``s, k``: ``(inputs, outputs)`` record fields."""
    ins: list[dict[str, Any]] = []
    outs: list[dict[str, Any]] = []
    decl_of: dict[str, tuple[str, int]] = {}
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
        elif typ == "logical" and rank == 0:
            ty, expr = "l", dummy
        else:
            raise SystemExit(
                f"{routine.name}: argument {dummy} ({typ} rank {rank})"
                " not supported"
            )
        e = {"name": f"arg_{dummy}", "type": ty, "expr": expr}
        if intent in ("in", "inout"):
            ins.append(e)
        if intent in ("out", "inout"):
            outs.append(e)
    return ins, outs


def build_spec(mesa_dir: pathlib.Path, routines: list[str]) -> dict[str, Any]:
    """Record specification of every routine (also the Rust side's input)."""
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
        reads = [field_entry(f) for f in ts["reads"].values()]
        writes = [field_entry(f) for f in ts["writes"].values()]
        a_in, a_out = arg_entries(routine)
        fam = name.upper()
        spec["routines"][fam] = {
            "file": file,
            "routine": name,
            "line": routine.line,
            "in": [e for e in reads if e["type"] and e["kind"] != "whole"]
            + a_in,
            "static": [e for e in reads if e["type"] and e["kind"] == "whole"],
            "out": [e for e in writes if e["type"] and e["kind"] != "whole"]
            + a_out,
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
    put = f"call fm_put_{e['type']}(buf, n, {e['expr']})"
    if not e.get("pointer"):
        return indent + put
    ref = f"s% {e['name']}"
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
        f"      use star_utils, only: {PUT_NAMES}",
        *[f"      {u}" for u in routine.uses],
        "      integer, intent(in) :: phase",
        "      integer, intent(inout) :: seq",
        *_dummy_decls(routine, as_input=True),
        f"      character(len={BUF_LEN}), save :: buf",
        "      integer :: n, u",
        "      integer, save :: counter = 0",
        "      logical, save :: schema_written = .false.",
        "!$omp critical (fm_replay)",
        "      u = fm_replay_unit(s)",
        "      if (phase == 0) seq = 0",
        "      if (u /= 0 .and. fm_replay_zone_ok(k)) then",
        "         if (.not. schema_written) then",
        "            schema_written = .true.",
        f"            write(u, '(A)') {_schema('SIN_' + fam, r['in'])}",
        f"            write(u, '(A)') {_schema('SOUT_' + fam, r['out'])}",
        "            write(u, '(A)') "
        + _schema("SST_" + fam, r["static"], "id:i"),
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
            f"      use star_utils, only: {SNAP_EXPORTS}",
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
    return text.replace(STAR_UTILS_END, code + STAR_UTILS_END), count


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
    changed outside cell ``k`` (``outside_k``), and static writes never seen
    to change (``static_only``: a superset entry, or a write of an unchanged
    value).
    """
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
                if (lo, hi) != (k, k) and (lo, hi) != (0, 0):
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
