# SPDX-License-Identifier: GPL-3.0-or-later
"""Inserts declarative record/replay capture hooks into MESA 26.4.1.

Reads routine probe definitions from ``probes.toml`` (or a custom manifest via
``--probes``), generates the shared ``star_utils`` helpers (``fm_replay_unit``,
``fm_replay_zone_ok``, ``fm_put_*``, ``fm_kv_*``) and per-family Fortran
capture writers, and injects call-site hooks without altering any MESA
expression, branch, or arithmetic order.

Line format (fields separated by one space)::

    RUN
    SCHEMA <family> <name>:<type> ...
    [CONFIG <family> <key>=<value> ...]
    <family> <field> <field> ...

Supported field types are ``i`` (integer), ``l`` (logical ``T``/``F``), ``s``
(string without spaces), ``r`` (``real(dp)`` IEEE-754 hex bits ``Z16.16``),
``a`` (``auto_diff_real_star_order1``), ``v`` (dense ``real(dp)`` vector),
``iv`` (integer vector), and ``sv`` (sparse ``real(dp)`` vector
``<len>`` or ``<len>:<1-based idx>:<bits>,...``).

Usage::

    python replay_patch.py <overlay>/star/private
    python replay_patch.py <overlay> --probes custom.toml --families TDC,EOS
    python replay_patch.py --list
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PROBES_PATH = pathlib.Path(__file__).resolve().with_name("probes.toml")
VALID_FIELD_TYPES = frozenset({"i", "l", "s", "r", "a", "v", "iv", "sv"})
VALID_KINDS = frozenset({"kernel", "compare_only"})
CONTEXT_DEFAULTS = {
    "site": "site",
    "id": "s% id",
    "model": "s% model_number",
    "solver_iter": "s% solver_iter",
    "k": "k",
}

COMMON_EXPORTS = (
    "fm_replay_unit",
    "fm_replay_zone_ok",
    "fm_put_i",
    "fm_put_l",
    "fm_put_s",
    "fm_put_r",
    "fm_put_a",
    "fm_put_v",
    "fm_put_iv",
    "fm_put_sv",
    "fm_kv_r",
    "fm_kv_i",
    "fm_kv_l",
    "fm_kv_s",
)
COMMON_NAMES = ", ".join(COMMON_EXPORTS)

STAR_UTILS_PUBLIC_ANCHOR = (
    "      private\n      public :: eval_min_cell_collapse_time\n"
)
STAR_UTILS_END = "      end module star_utils\n"


@dataclass(frozen=True)
class ProbeConfigField:
    """One control entry in a family's ``CONFIG`` block."""

    name: str
    kind: str
    count: int = 1


@dataclass(frozen=True)
class ProbeConfigFortran:
    """Fortran handle lookup parameters for emitting ``CONFIG <FAMILY>``."""

    uses: tuple[str, ...] = ()
    handle_decl: str = ""
    lookup: str = ""
    status_var: str = "ierr_rq"
    handle_var: str = "rq"
    emit_overrides: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeSite:
    """One instrumented call site in a MESA Fortran source file."""

    site_id: int
    start: str = ""
    end: str = ""
    anchor: str = ""
    insert: str = ""
    # Caller file when it differs from ``ProbeFortran.file``; that file then
    # gets its own writer copy ``<subroutine>_<file stem>``.
    file: str = ""
    # ``explicit`` sites only: insert after (default) or before the anchor.
    position: str = "after"
    # Zone index expression substituted for ``{k}`` in ``call_repl`` (a
    # caller without an integer ``k`` records zone 0).
    k: str = "k"


@dataclass(frozen=True)
class ProbeFortran:
    """Fortran overlay specification for one probe family."""

    file: str
    subroutine: str
    end_anchor: str
    call_mode: str = "explicit"
    doc: str = ""
    call_head: str = ""
    call_repl: str = ""
    pre_call: str = ""
    decl_anchor: str = ""
    decl_insert: str = ""
    use_common_in_subroutine: bool = False
    wrapper_signature: tuple[str, ...] = ()
    extra_decls: dict[str, str] = field(default_factory=dict)
    # Explicit array bounds for a writer parameter (``name(dims)``), copied
    # from the callee's declaration so sequence association matches upstream.
    extra_dims: dict[str, str] = field(default_factory=dict)
    emit_overrides: dict[str, str] = field(default_factory=dict)
    chem_id_field: str = ""
    config: ProbeConfigFortran | None = None
    sites: tuple[ProbeSite, ...] = ()
    # ``end module`` anchors of further caller files named by sites.
    extra_end_anchors: dict[str, str] = field(default_factory=dict)

    def site_file(self, site: ProbeSite) -> str:
        """Caller file of ``site``."""
        return site.file or self.file

    def writer_name(self, file_spec: str) -> str:
        """Writer subroutine name inside ``file_spec``."""
        if file_spec == self.file:
            return self.subroutine
        return f"{self.subroutine}_{pathlib.PurePath(file_spec).stem.lower()}"


@dataclass(frozen=True)
class ProbeSpec:
    """Complete declarative probe definition from ``probes.toml``."""

    family: str
    kind: str
    rank: int
    key_fields: tuple[str, ...]
    schema: str
    fields: tuple[tuple[str, str], ...]
    config_fields: tuple[ProbeConfigField, ...] = ()
    fortran: ProbeFortran | None = None


@dataclass(frozen=True)
class ProbeManifest:
    """Parsed ``probes.toml`` manifest."""

    version: int
    marker: str
    context: str
    key_fields: tuple[str, ...]
    max_line_len: int
    probes: tuple[ProbeSpec, ...]

    def by_family(self, family: str) -> ProbeSpec:
        """Looks up a probe by uppercase family tag."""
        for p in self.probes:
            if p.family == family:
                return p
        raise KeyError(f"unknown probe family: {family}")

    def filter_families(self, selected: set[str] | None) -> ProbeManifest:
        """Returns a manifest restricted to ``selected`` family names."""
        if not selected:
            return self
        known = {p.family for p in self.probes}
        unknown = sorted(selected - known)
        if unknown:
            raise ValueError(
                f"unknown probe families requested: {', '.join(unknown)}"
            )
        kept = tuple(p for p in self.probes if p.family in selected)
        return ProbeManifest(
            version=self.version,
            marker=self.marker,
            context=self.context,
            key_fields=self.key_fields,
            max_line_len=self.max_line_len,
            probes=kept,
        )


def parse_schema(schema: str) -> tuple[tuple[str, str], ...]:
    """Parses and validates a whitespace-separated ``name:type`` schema."""
    fields: list[tuple[str, str]] = []
    for tok in schema.split():
        if ":" not in tok:
            raise ValueError(f"schema token `{tok}` lacks `:`")
        name, ty = tok.split(":", 1)
        if ty not in VALID_FIELD_TYPES:
            raise ValueError(f"unknown field type `{ty}` in `{tok}`")
        fields.append((name, ty))
    if not fields:
        raise ValueError("probe schema cannot be empty")
    return tuple(fields)


def _schema_from_fields_list(items: list[dict[str, Any]]) -> str:
    tokens: list[str] = []
    for item in items:
        name = str(item["name"])
        ty = str(item["type"])
        if ty not in VALID_FIELD_TYPES:
            raise ValueError(f"unknown field type `{ty}` on `{name}`")
        tokens.append(f"{name}:{ty}")
    return " ".join(tokens)


def _parse_probe_entry(
    raw: dict[str, Any], default_keys: tuple[str, ...]
) -> ProbeSpec | None:
    if not bool(raw.get("enabled", True)):
        return None
    family = str(raw["family"])
    kind = str(raw.get("kind", "kernel"))
    if kind not in VALID_KINDS:
        raise ValueError(f"{family}: invalid kind `{kind}`")
    default_rank = 0 if kind == "compare_only" else 1
    rank = int(raw.get("rank", default_rank))
    key_fields = tuple(str(k) for k in raw.get("key_fields", default_keys))
    if "schema" in raw:
        schema = " ".join(str(raw["schema"]).split())
    elif "fields" in raw:
        schema = _schema_from_fields_list(raw["fields"])
    else:
        raise ValueError(f"{family}: missing `schema` or `fields`")
    fields = parse_schema(schema)

    cfg_fields: list[ProbeConfigField] = []
    raw_cfg = raw.get("config")
    if isinstance(raw_cfg, dict):
        for cf in raw_cfg.get("fields", ()):
            cfg_fields.append(
                ProbeConfigField(
                    name=str(cf["name"]),
                    kind=str(cf["type"]),
                    count=int(cf.get("count", 1)),
                )
            )

    fortran: ProbeFortran | None = None
    raw_ftn = raw.get("fortran")
    if isinstance(raw_ftn, dict):
        extra_decls: dict[str, str] = {}
        extra_dims: dict[str, str] = {}
        for ed in raw_ftn.get("extra_decls", ()):
            ed_ty = str(ed["type"])
            for nm in ed.get("names", ()):
                extra_decls[str(nm)] = ed_ty
                if "dims" in ed:
                    if ed_ty not in ("v", "sv", "iv", "m2"):
                        raise ValueError(
                            f"{family}: `dims` on non-array `{nm}` ({ed_ty})"
                        )
                    extra_dims[str(nm)] = str(ed["dims"])
        emit_ovr = {
            str(k): str(v) for k, v in raw_ftn.get("emit_overrides", {}).items()
        }
        raw_fc = raw_ftn.get("config")
        cfg_ftn: ProbeConfigFortran | None = None
        if isinstance(raw_fc, dict):
            cfg_ftn = ProbeConfigFortran(
                uses=tuple(str(u) for u in raw_fc.get("uses", ())),
                handle_decl=str(raw_fc.get("handle_decl", "")),
                lookup=str(raw_fc.get("lookup", "")),
                status_var=str(raw_fc.get("status_var", "ierr_rq")),
                handle_var=str(raw_fc.get("handle_var", "rq")),
                emit_overrides={
                    str(k): str(v)
                    for k, v in raw_fc.get("emit_overrides", {}).items()
                },
            )
        sites = tuple(
            ProbeSite(
                site_id=int(s["id"]),
                start=str(s.get("start", "")),
                end=str(s.get("end", "")),
                anchor=str(s.get("anchor", "")),
                insert=str(s.get("insert", "")),
                file=str(s.get("file", "")),
                position=str(s.get("position", "after")),
                k=str(s.get("k", "k")),
            )
            for s in raw_ftn.get("sites", ())
        )
        for site in sites:
            if site.position not in ("after", "before"):
                raise ValueError(
                    f"{family}: site {site.site_id} position "
                    f"`{site.position}` is not `after` or `before`"
                )
        extra_end = {
            str(e["file"]): str(e["end_anchor"])
            for e in raw_ftn.get("extra_files", ())
        }
        for site in sites:
            if (
                site.file
                and site.file != raw_ftn["file"]
                and (site.file not in extra_end)
            ):
                raise ValueError(
                    f"{family}: site {site.site_id} file `{site.file}` has "
                    "no `extra_files` end_anchor"
                )
        fortran = ProbeFortran(
            file=str(raw_ftn["file"]),
            subroutine=str(raw_ftn["subroutine"]),
            end_anchor=str(raw_ftn["end_anchor"]),
            call_mode=str(raw_ftn.get("call_mode", "explicit")),
            doc=str(raw_ftn.get("doc", "")),
            call_head=str(raw_ftn.get("call_head", "")),
            call_repl=str(raw_ftn.get("call_repl", "")),
            pre_call=str(raw_ftn.get("pre_call", "")),
            decl_anchor=str(raw_ftn.get("decl_anchor", "")),
            decl_insert=str(raw_ftn.get("decl_insert", "")),
            use_common_in_subroutine=bool(
                raw_ftn.get("use_common_in_subroutine", False)
            ),
            wrapper_signature=tuple(
                str(x) for x in raw_ftn.get("wrapper_signature", ())
            ),
            extra_decls=extra_decls,
            extra_dims=extra_dims,
            emit_overrides=emit_ovr,
            chem_id_field=str(raw_ftn.get("chem_id_field", "")),
            config=cfg_ftn,
            sites=sites,
            extra_end_anchors=extra_end,
        )

    return ProbeSpec(
        family=family,
        kind=kind,
        rank=rank,
        key_fields=key_fields,
        schema=schema,
        fields=fields,
        config_fields=tuple(cfg_fields),
        fortran=fortran,
    )


def load_manifest(
    path: pathlib.Path | None = None, families: set[str] | None = None
) -> ProbeManifest:
    """Loads a declarative ``probes.toml`` manifest via ``tomllib``."""
    src = path or DEFAULT_PROBES_PATH
    with src.open("rb") as fh:
        data = tomllib.load(fh)
    version = int(data.get("version", 1))
    marker = str(data.get("marker", "SPYRES_REPLAY"))
    context = str(data.get("context", "site:i id:i model:i solver_iter:i k:i"))
    default_keys = tuple(
        str(k)
        for k in data.get("key_fields", ("site", "model", "solver_iter", "k"))
    )
    max_line_len = int(data.get("max_line_len", 65536))
    probes: list[ProbeSpec] = []
    for raw in data.get("probes", ()):
        spec = _parse_probe_entry(raw, default_keys)
        if spec is not None:
            probes.append(spec)
    manifest = ProbeManifest(
        version=version,
        marker=marker,
        context=context,
        key_fields=default_keys,
        max_line_len=max_line_len,
        probes=tuple(probes),
    )
    return manifest.filter_families(families)


def _fortran_schema_write(family: str, schema: str) -> str:
    """Formats a ``write(unit, '(A)') 'SCHEMA ...'`` statement safely within
    Fortran free-form line width."""
    text = f"SCHEMA {family} {schema}"
    chunk = 60
    parts = [text[i : i + chunk] for i in range(0, len(text), chunk)]
    if len(parts) == 1:
        return f"            write(unit, '(A)') '{parts[0]}'"
    lines = ["            write(unit, '(A)') &"]
    for idx, part in enumerate(parts):
        suffix = " // &" if idx + 1 < len(parts) else ""
        lines.append(f"               '{part}'{suffix}")
    return "\n".join(lines)


def render_common(manifest: ProbeManifest) -> str:
    """Generates shared ``star_utils.f90`` unit, zone filter, and encoders."""
    marker = manifest.marker
    schema_writes = "\n".join(
        _fortran_schema_write(p.family, p.schema) for p in manifest.probes
    )
    return f"""
   ! Added by the {marker} overlay (SPYRES record/replay capture):
   ! output only, no arithmetic of MESA.
   integer function fm_replay_unit(s) result(u)
      ! Output unit for a record of star s, or 0 when none is written.
      ! Called only inside the fm_replay critical section.
      type (star_info), pointer :: s
      integer, parameter :: max_ids = 16
      integer, save :: unit = 0, nmax = 1, first_model = -huge(1)
      logical, save :: initialised = .false.
      integer, save :: nseen(max_ids) = 0, last_model(max_ids) = -huge(1)
      character(len=1024) :: path
      integer :: st
      u = 0
      if (.not. initialised) then
         initialised = .true.
         call get_environment_variable('{marker}', path, status=st)
         if (st == 0 .and. len_trim(path) > 0) then
            open(newunit=unit, file=trim(path), status='unknown', &
               position='append', action='write')
            write(unit, '(A)') 'RUN'
{schema_writes}
            call get_environment_variable('{marker}_MODELS', path, status=st)
            if (st == 0 .and. len_trim(path) > 0) read(path, *) nmax
            call get_environment_variable('{marker}_FIRST', path, status=st)
            if (st == 0 .and. len_trim(path) > 0) read(path, *) first_model
         end if
      end if
      if (unit == 0 .or. s% id < 1 .or. s% id > max_ids) return
      if (s% model_number < first_model) return
      if (s% model_number /= last_model(s% id)) then
         if (nseen(s% id) >= nmax) return
         nseen(s% id) = nseen(s% id) + 1
         last_model(s% id) = s% model_number
      end if
      u = unit
   end function fm_replay_unit


   logical function fm_replay_zone_ok(k) result(ok)
      ! Returns true when zone k falls inside {marker}_ZONES, or whenever
      ! {marker}_ZONES is unset/blank. Called under the fm_replay lock.
      integer, intent(in) :: k
      integer, parameter :: max_ranges = 64
      logical, save :: initialised = .false., active = .false.
      integer, save :: nranges = 0
      integer, save :: rlo(max_ranges) = 0, rhi(max_ranges) = 0
      character(len=1024) :: spec
      character(len=64) :: tok
      integer :: st, p, cpos, dpos, lo, hi, slen
      ok = .true.
      if (.not. initialised) then
         initialised = .true.
         call get_environment_variable('{marker}_ZONES', spec, status=st)
         if (st == 0 .and. len_trim(spec) > 0) then
            active = .true.
            slen = len_trim(spec)
            p = 1
            do while (p <= slen .and. nranges < max_ranges)
               cpos = index(spec(p:slen), ',')
               if (cpos == 0) then
                  tok = adjustl(spec(p:slen))
                  p = slen + 1
               else
                  tok = adjustl(spec(p:p+cpos-2))
                  p = p + cpos
               end if
               if (len_trim(tok) == 0) cycle
               dpos = index(trim(tok), '-')
               if (dpos > 1) then
                  read(tok(1:dpos-1), *, iostat=st) lo
                  if (st == 0) read(tok(dpos+1:), *, iostat=st) hi
               else
                  read(tok, *, iostat=st) lo
                  hi = lo
               end if
               if (st == 0) then
                  nranges = nranges + 1
                  rlo(nranges) = lo
                  rhi(nranges) = hi
               end if
            end do
         end if
      end if
      if (.not. active) return
      ok = .false.
      do p = 1, nranges
         if (k >= rlo(p) .and. k <= rhi(p)) then
            ok = .true.
            return
         end if
      end do
   end function fm_replay_zone_ok


   subroutine fm_put_i(buf, n, i)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      integer, intent(in) :: i
      character(len=24) :: tmp
      write(tmp, '(I0)') i
      buf(n+1:n+1+len_trim(tmp)) = ' ' // trim(tmp)
      n = n + 1 + len_trim(tmp)
   end subroutine fm_put_i


   subroutine fm_put_l(buf, n, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      logical, intent(in) :: x
      if (x) then
         buf(n+1:n+2) = ' T'
      else
         buf(n+1:n+2) = ' F'
      end if
      n = n + 2
   end subroutine fm_put_l


   subroutine fm_put_s(buf, n, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: x
      buf(n+1:n+1+len_trim(x)) = ' ' // trim(x)
      n = n + 1 + len_trim(x)
   end subroutine fm_put_s


   subroutine fm_put_r(buf, n, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      real(dp), intent(in) :: x
      write(buf(n+1:n+17), '(1X,Z16.16)') transfer(x, 0_8)
      n = n + 17
   end subroutine fm_put_r


   subroutine fm_put_a(buf, n, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      type(auto_diff_real_star_order1), intent(in) :: x
      character(len=40) :: tmp
      integer :: i
      call fm_put_r(buf, n, x% val)
      do i = 1, size(x% d1Array)
         if (transfer(x% d1Array(i), 0_8) /= 0_8) then
            write(tmp, '(A,I0,A,Z16.16)') '/', i, ':', &
               transfer(x% d1Array(i), 0_8)
            buf(n+1:n+len_trim(tmp)) = trim(tmp)
            n = n + len_trim(tmp)
         end if
      end do
   end subroutine fm_put_a


   subroutine fm_put_v(buf, n, x)
      ! A real vector: bit patterns joined by commas, one field.
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      real(dp), intent(in) :: x(:)
      integer :: i
      buf(n+1:n+1) = ' '
      n = n + 1
      do i = 1, size(x)
         if (i > 1) then
            buf(n+1:n+1) = ','
            n = n + 1
         end if
         write(buf(n+1:n+16), '(Z16.16)') transfer(x(i), 0_8)
         n = n + 16
      end do
   end subroutine fm_put_v


   subroutine fm_put_iv(buf, n, x)
      ! An integer vector joined by commas, one field.
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      integer, intent(in) :: x(:)
      character(len=24) :: tmp
      integer :: i
      buf(n+1:n+1) = ' '
      n = n + 1
      do i = 1, size(x)
         if (i > 1) then
            buf(n+1:n+1) = ','
            n = n + 1
         end if
         write(tmp, '(I0)') x(i)
         buf(n+1:n+len_trim(tmp)) = trim(tmp)
         n = n + len_trim(tmp)
      end do
   end subroutine fm_put_iv


   subroutine fm_put_sv(buf, n, x)
      ! Sparse real vector: <len> or <len>:<1-based idx>:<bits>,...
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      real(dp), intent(in) :: x(:)
      character(len=40) :: tmp
      integer :: i
      logical :: any_nz
      write(tmp, '(I0)') size(x)
      buf(n+1:n+1+len_trim(tmp)) = ' ' // trim(tmp)
      n = n + 1 + len_trim(tmp)
      any_nz = .false.
      do i = 1, size(x)
         if (transfer(x(i), 0_8) /= 0_8) then
            if (.not. any_nz) then
               any_nz = .true.
               write(tmp, '(A,I0,A,Z16.16)') ':', i, ':', transfer(x(i), 0_8)
            else
               write(tmp, '(A,I0,A,Z16.16)') ',', i, ':', transfer(x(i), 0_8)
            end if
            buf(n+1:n+len_trim(tmp)) = trim(tmp)
            n = n + len_trim(tmp)
         end if
      end do
   end subroutine fm_put_sv


   subroutine fm_kv_name(buf, n, name)
      ! ' <name>=' of a CONFIG entry.
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: name
      buf(n+1:n+2+len(name)) = ' ' // name // '='
      n = n + 2 + len(name)
   end subroutine fm_kv_name


   subroutine fm_kv_r(buf, n, name, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: x
      call fm_kv_name(buf, n, name)
      write(buf(n+1:n+16), '(Z16.16)') transfer(x, 0_8)
      n = n + 16
   end subroutine fm_kv_r


   subroutine fm_kv_i(buf, n, name, i)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: name
      integer, intent(in) :: i
      character(len=24) :: tmp
      call fm_kv_name(buf, n, name)
      write(tmp, '(I0)') i
      buf(n+1:n+len_trim(tmp)) = trim(tmp)
      n = n + len_trim(tmp)
   end subroutine fm_kv_i


   subroutine fm_kv_l(buf, n, name, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: name
      logical, intent(in) :: x
      call fm_kv_name(buf, n, name)
      if (x) then
         buf(n+1:n+1) = 'T'
      else
         buf(n+1:n+1) = 'F'
      end if
      n = n + 1
   end subroutine fm_kv_l


   subroutine fm_kv_s(buf, n, name, x)
      ! A string control between single quotes; blanks inside it are
      ! written as '~' so that the entry stays one token.
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: n
      character(len=*), intent(in) :: name, x
      integer :: i
      call fm_kv_name(buf, n, name)
      buf(n+1:n+1) = "'"
      n = n + 1
      do i = 1, len_trim(x)
         if (x(i:i) == ' ') then
            buf(n+1:n+1) = '~'
         else
            buf(n+1:n+1) = x(i:i)
         end if
         n = n + 1
      end do
      buf(n+1:n+1) = "'"
      n = n + 1
   end subroutine fm_kv_s


"""


def _wrap_fortran_list(prefix: str, items: list[str], indent: str) -> str:
    """Formats a comma-separated Fortran argument or declaration list."""
    lines: list[str] = []
    cur = prefix
    for idx, item in enumerate(items):
        sep = ", " if idx + 1 < len(items) else ""
        piece = f"{item}{sep}"
        if len(cur) + len(piece) > 74 and cur != prefix:
            lines.append(f"{cur.rstrip()} &")
            cur = f"{indent}{piece}"
        else:
            cur += piece
    lines.append(cur)
    return "\n".join(lines)


def _fortran_decl_for(
    ty: str, names: list[str], dims: dict[str, str] | None = None
) -> str:
    prefixes = {
        "i": "      integer, intent(in) :: ",
        "l": "      logical, intent(in) :: ",
        "s": "      character(len=*), intent(in) :: ",
        "r": "      real(dp), intent(in) :: ",
        "a": "      type(auto_diff_real_star_order1), intent(in) :: ",
        "v": "      real(dp), intent(in) :: ",
        "sv": "      real(dp), intent(in) :: ",
        "iv": "      integer, intent(in) :: ",
        "m2": "      real(dp), intent(in) :: ",
    }
    if ty not in prefixes:
        raise ValueError(f"unsupported Fortran parameter type `{ty}`")
    dims = dims or {}
    if ty in ("v", "sv", "iv"):
        formatted = [f"{n}({dims.get(n, ':')})" for n in names]
    elif ty == "m2":
        formatted = [f"{n}({dims.get(n, ':,:')})" for n in names]
    else:
        formatted = names
    return _wrap_fortran_list(prefixes[ty], formatted, "         ")


def render_config_writer(probe: ProbeSpec, indent: str = "         ") -> str:
    """Generates ``call fm_kv_<kind>(...)`` statements for a config block."""
    if not probe.config_fields or probe.fortran is None:
        return ""
    cfg_ftn = probe.fortran.config
    handle = cfg_ftn.handle_var if cfg_ftn is not None else "rq"
    overrides = cfg_ftn.emit_overrides if cfg_ftn is not None else {}
    lines: list[str] = []
    for cf in probe.config_fields:
        for idx in range(1, cf.count + 1):
            label = cf.name if cf.count == 1 else f"{cf.name}({idx})"
            expr = overrides.get(label, f"{handle}% {label}")
            lines.append(
                f"{indent}call fm_kv_{cf.kind}(buf, n, '{label}', {expr})"
            )
    return "\n".join(lines)


def render_subroutine(
    probe: ProbeSpec,
    manifest: ProbeManifest,
    include_use_common: bool,
    name: str | None = None,
) -> str:
    """Generates the complete Fortran writer subroutine for one probe."""
    ftn = probe.fortran
    if ftn is None:
        return ""
    name = name or ftn.subroutine
    field_map = dict(probe.fields)
    type_lookup: dict[str, str] = {}
    for fname, fty in probe.fields:
        type_lookup[fname] = fty
        if fname.startswith("out_"):
            type_lookup.setdefault(fname[4:], fty)
    for fname, ovr_expr in ftn.emit_overrides.items():
        if ovr_expr.isidentifier() and fname in field_map:
            type_lookup.setdefault(ovr_expr, field_map[fname])
    for k, v in ftn.extra_decls.items():
        type_lookup[k] = v

    if ftn.wrapper_signature:
        sig_params = list(ftn.wrapper_signature)
    else:
        sig_params = [
            fname
            for fname, _ in probe.fields
            if fname not in CONTEXT_DEFAULTS and fname != ftn.chem_id_field
        ]

    header_args = ["s", "k", "site", *sig_params]
    sig_line = _wrap_fortran_list(
        f"   subroutine {name}(", header_args, "         "
    )
    sig_line += ")"

    lines = [sig_line]
    if ftn.doc:
        lines.append(f"      ! {ftn.doc}")
    if include_use_common or ftn.use_common_in_subroutine:
        lines.append(f"      use star_utils, only: {COMMON_NAMES}")
    if ftn.config is not None:
        lines.extend(f"      {u}" for u in ftn.config.uses)
    lines.append("      type (star_info), pointer :: s")

    # Parameter declarations preserving order within each Fortran type group.
    by_ty: dict[str, list[str]] = {"i": ["k", "site"]}
    for pname in sig_params:
        pty = type_lookup.get(pname)
        if pty is None:
            raise ValueError(
                f"{probe.family}: cannot infer Fortran type for param `{pname}`"
            )
        by_ty.setdefault(pty, []).append(pname)
    for ty in ("i", "l", "s", "r", "a", "v", "sv", "iv", "m2"):
        pnames = by_ty.get(ty)
        if pnames:
            lines.append(_fortran_decl_for(ty, pnames, ftn.extra_dims))

    lines.append(f"      character(len={manifest.max_line_len}) :: buf")
    has_chem = bool(ftn.chem_id_field)
    if has_chem:
        lines.append("      character(len=16) :: tmp")
    if ftn.config is not None and probe.config_fields:
        lines.append("      integer :: n, u, ierr_rq")
        if has_chem:
            lines.append("      integer :: j")
        if ftn.config.handle_decl:
            lines.append(f"      {ftn.config.handle_decl}")
        lines.append("      logical, save :: config_written(16) = .false.")
    else:
        lines.append("      integer :: n, u")
        if has_chem:
            lines.append("      integer :: j")

    lines.append("!$omp critical (fm_replay)")
    lines.append("      u = fm_replay_unit(s)")

    if ftn.config is not None and probe.config_fields:
        prefix = f"CONFIG {probe.family}"
        lines.extend(
            [
                "      if (u /= 0) then",
                "         if (.not. config_written(s% id)) then",
                "            config_written(s% id) = .true.",
                f"            buf = '{prefix}'",
                f"            n = {len(prefix)}",
                f"            {ftn.config.lookup}",
                f"            if ({ftn.config.status_var} == 0) then",
                render_config_writer(probe, indent="               "),
                "            end if",
                "            write(u, '(A)') buf(1:n)",
                "         end if",
                "      end if",
            ]
        )

    lines.extend(
        [
            "      if (u /= 0 .and. fm_replay_zone_ok(k)) then",
            f"         buf = '{probe.family}'",
            f"         n = {len(probe.family)}",
        ]
    )

    for fname, _fty in probe.fields:
        if ftn.chem_id_field and fname == ftn.chem_id_field:
            lines.extend(
                [
                    "         do j = 1, s% species",
                    "            write(tmp, '(I0)') s% chem_id(j)",
                    "            if (j == 1) then",
                    "               buf(n+1:n+1+len_trim(tmp)) = "
                    "' ' // trim(tmp)",
                    "               n = n + 1 + len_trim(tmp)",
                    "            else",
                    "               buf(n+1:n+1+len_trim(tmp)) = "
                    "',' // trim(tmp)",
                    "               n = n + 1 + len_trim(tmp)",
                    "            end if",
                    "         end do",
                ]
            )
            continue
        expr = ftn.emit_overrides.get(fname)
        if expr is None:
            if fname in CONTEXT_DEFAULTS:
                expr = CONTEXT_DEFAULTS[fname]
            elif fname.startswith("out_") and fname[4:] in sig_params:
                expr = fname[4:]
            else:
                expr = fname
        put_fn = f"fm_put_{field_map[fname]}"
        lines.append(f"         call {put_fn}(buf, n, {expr})")

    lines.extend(
        [
            "         write(u, '(A)') buf(1:n)",
            "      end if",
            "!$omp end critical (fm_replay)",
            f"   end subroutine {name}",
            "",
        ]
    )
    return "\n" + "\n".join(lines) + "\n"


def _replace_once(text: str, anchor: str, new: str, what: str) -> str:
    """Returns ``text`` with the single ``anchor`` replaced by ``new``."""
    count = text.count(anchor)
    if count != 1:
        raise ValueError(f"{what}: anchor found {count} times")
    return text.replace(anchor, new)


def _insert_wrapper_site(
    text: str, ftn: ProbeFortran, site: ProbeSite, writer: str | None = None
) -> str:
    count = text.count(site.start)
    if count != 1:
        raise ValueError(
            f"call anchor ({ftn.subroutine} site {site.site_id}) found "
            f"{count} times:\n{site.start}"
        )
    idx_start = text.index(site.start) + 1
    idx_end = text.index(site.end, idx_start) + len(site.end)
    call_stmt = text[idx_start:idx_end]
    first_line = site.start[1:]
    indent = first_line[: len(first_line) - len(first_line.lstrip())]
    before = ftn.pre_call.format(indent=indent, site=site.site_id)
    repl = ftn.call_repl.format(site=site.site_id, k=site.k)
    if writer and writer != ftn.subroutine:
        repl = repl.replace(f"{ftn.subroutine}(", f"{writer}(")
    if ftn.call_head not in call_stmt:
        raise ValueError(
            f"{ftn.subroutine}: call_head `{ftn.call_head}` missing in "
            f"site {site.site_id}"
        )
    record_stmt = call_stmt.replace(ftn.call_head, repl, 1)
    return text[:idx_start] + before + call_stmt + record_stmt + text[idx_end:]


def patch_file_for_probes(
    file_name: str,
    text: str,
    probes: list[ProbeSpec],
    manifest: ProbeManifest,
) -> str:
    """Applies declarative capture hooks and generated writers to one file."""
    if manifest.marker in text:
        raise ValueError(f"{file_name} is already patched")
    if file_name == "star_utils.f90":
        text = _replace_once(
            text,
            STAR_UTILS_PUBLIC_ANCHOR,
            STAR_UTILS_PUBLIC_ANCHOR + f"      public :: {COMMON_NAMES}\n",
            "star_utils public list",
        )
        return _replace_once(
            text,
            STAR_UTILS_END,
            render_common(manifest) + STAR_UTILS_END,
            "end module star_utils",
        )

    # Writers need the helpers unless the module imports all of star_utils
    # (``only:`` imports, here or inside routines, do not reach them).
    need_common = (
        re.search(
            r"^\s*use\s+star_utils\s*$", text, re.IGNORECASE | re.MULTILINE
        )
        is None
    )
    writers = ""
    end_anchor: str | None = None
    for probe in probes:
        ftn = probe.fortran
        if ftn is None:
            continue
        here = [s for s in ftn.sites if ftn.site_file(s) == file_name]
        primary = file_name == ftn.file
        if not here and not primary:
            continue
        writer = ftn.writer_name(file_name)
        if primary and ftn.decl_anchor and ftn.decl_insert:
            text = _replace_once(
                text,
                ftn.decl_anchor,
                ftn.decl_anchor + ftn.decl_insert,
                f"{probe.family} declarations",
            )
        for site in here:
            if ftn.call_mode == "wrapper":
                text = _insert_wrapper_site(text, ftn, site, writer)
            elif ftn.call_mode == "explicit":
                rendered_ins = site.insert.format(site=site.site_id)
                if writer != ftn.subroutine:
                    rendered_ins = rendered_ins.replace(
                        f"{ftn.subroutine}(", f"{writer}("
                    )
                if site.position == "before":
                    # Anchor starts at a line break; the record precedes it.
                    new = "\n" + rendered_ins + site.anchor[1:]
                else:
                    new = site.anchor + rendered_ins
                text = _replace_once(
                    text,
                    site.anchor,
                    new,
                    f"{probe.family} site {site.site_id}",
                )
            else:
                raise ValueError(
                    f"{probe.family}: unknown call_mode `{ftn.call_mode}`"
                )
        this_end = (
            ftn.end_anchor if primary else ftn.extra_end_anchors[file_name]
        )
        if end_anchor is None:
            end_anchor = this_end
        elif end_anchor != this_end:
            raise ValueError(
                f"{file_name}: conflicting end_anchor `{this_end}`"
            )
        writers += render_subroutine(probe, manifest, need_common, writer)

    if end_anchor is not None and writers:
        banner = (
            f"\n   ! Added by the {manifest.marker} overlay: "
            "output only, no arithmetic of MESA.\n"
        )
        text = _replace_once(
            text,
            end_anchor,
            banner + writers + end_anchor,
            f"{file_name} end_anchor",
        )
    return text


def resolve_probe_file(
    target_root: pathlib.Path, file_spec: str
) -> pathlib.Path:
    """Resolves a probe target path inside ``star/private`` or MESA root."""
    if "/" not in file_spec:
        if (target_root / "star" / "private").is_dir():
            return target_root / "star" / "private" / file_spec
        return target_root / file_spec
    if (target_root / file_spec).exists():
        return target_root / file_spec
    if target_root.name == "private" and target_root.parent.name == "star":
        return target_root.parent.parent / file_spec
    return target_root / file_spec


def group_probes_by_file(manifest: ProbeManifest) -> dict[str, list[ProbeSpec]]:
    """Groups active probes that declare Fortran hooks by target file."""
    grouped: dict[str, list[ProbeSpec]] = {}
    for probe in manifest.probes:
        ftn = probe.fortran
        if ftn is not None and ftn.sites:
            files = [ftn.file] + [
                f
                for f in dict.fromkeys(ftn.site_file(s) for s in ftn.sites)
                if f != ftn.file
            ]
            for f in files:
                grouped.setdefault(f, []).append(probe)
    return grouped


def required_package_dirs(manifest: ProbeManifest) -> set[str]:
    """Top-level MESA module directories that patched files live in."""
    pkgs = {"star"}
    for probe in manifest.probes:
        ftn = probe.fortran
        if ftn is None:
            continue
        for f in [ftn.file, *(s.file for s in ftn.sites if s.file)]:
            if "/" in f:
                pkgs.add(f.split("/", 1)[0])
    return pkgs


def patch_tree(
    target_root: pathlib.Path,
    manifest: ProbeManifest,
    *,
    dry_run: bool = False,
) -> list[pathlib.Path]:
    """Applies ``star_utils.f90`` and probe patches under ``target_root``."""
    grouped = group_probes_by_file(manifest)
    touched: list[pathlib.Path] = []

    star_utils_path = resolve_probe_file(target_root, "star_utils.f90")
    star_utils_out = patch_file_for_probes(
        "star_utils.f90",
        star_utils_path.read_text(encoding="utf-8"),
        [],
        manifest,
    )
    if not dry_run:
        star_utils_path.write_text(star_utils_out, encoding="utf-8")
    touched.append(star_utils_path)

    new_users: list[str] = []
    for file_spec, file_probes in grouped.items():
        path = resolve_probe_file(target_root, file_spec)
        text = path.read_text(encoding="utf-8")
        out = patch_file_for_probes(
            file_spec,
            text,
            file_probes,
            manifest,
        )
        if "use star_utils" not in text and "use star_utils" in out:
            new_users.append(path.stem)
        if not dry_run:
            path.write_text(out, encoding="utf-8")
        touched.append(path)
    depend = target_root / "star" / "make" / ".depend"
    if new_users and depend.is_file():
        text = add_star_utils_dependency(
            depend.read_text(encoding="utf-8"), new_users
        )
        if not dry_run:
            depend.write_text(text, encoding="utf-8")
        touched.append(depend)
    return touched


def add_star_utils_dependency(depend: str, stems: list[str]) -> str:
    """Adds ``star_utils.mod`` to the make rules of files given writers.

    A writer inserted into a module that did not use ``star_utils`` before
    makes that module depend on ``star_utils.mod``; the generated
    ``star/make/.depend`` predates the edit, so without this ``make`` may
    compile the module against the unpatched ``star_utils.mod``.

    Raises:
        ValueError: If a file's rule is missing or ``star_utils`` itself
            depends on the file (a writer there would be circular).
    """
    lines = depend.split("\n")
    su = next((ln for ln in lines if ln.startswith("star_utils.o ")), None)
    if su is None:
        raise ValueError(".depend has no star_utils.o rule")
    for stem in stems:
        if f" {stem}.mod" in su:
            raise ValueError(
                f"star_utils depends on {stem}: a writer there is circular"
            )
        prefix = f"{stem}.o {stem}.mod :"
        idx = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
        if len(idx) != 1:
            raise ValueError(f".depend has {len(idx)} rules for {stem}.o")
        lines[idx[0]] = lines[idx[0]].rstrip() + " star_utils.mod "
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Backwards-compatible module exports generated from probes.toml
# ---------------------------------------------------------------------------

DEFAULT_MANIFEST = load_manifest()
MARKER = DEFAULT_MANIFEST.marker
CONTEXT = DEFAULT_MANIFEST.context
TDC_SCHEMA = DEFAULT_MANIFEST.by_family("TDC").schema
MLT_SCHEMA = DEFAULT_MANIFEST.by_family("MLT").schema
GETR_SCHEMA = DEFAULT_MANIFEST.by_family("GETR").schema
EOS_SCHEMA = DEFAULT_MANIFEST.by_family("EOS").schema
EOS_CONFIG_FIELDS: tuple[tuple[str, str, int], ...] = tuple(
    (f.name, f.kind, f.count)
    for f in DEFAULT_MANIFEST.by_family("EOS").config_fields
)


def _default_calls() -> list[tuple[str, str, str, int]]:
    out: list[tuple[str, str, str, int]] = []
    for fam in ("TDC", "MLT", "GETR"):
        ftn = DEFAULT_MANIFEST.by_family(fam).fortran
        if ftn is not None:
            for site in ftn.sites:
                out.append((site.start, site.end, fam.lower(), site.site_id))
    return out


CALLS: list[tuple[str, str, str, int]] = _default_calls()


def patch_star_utils(text: str) -> str:
    """Returns ``star_utils.f90`` with shared unit, zone filter, and writers."""
    return patch_file_for_probes("star_utils.f90", text, [], DEFAULT_MANIFEST)


def patch_turb_support(text: str) -> str:
    """Returns ``turb_support.f90`` with the TDC, MLT, and GETR captures."""
    turb_probes = [
        DEFAULT_MANIFEST.by_family(fam) for fam in ("TDC", "MLT", "GETR")
    ]
    return patch_file_for_probes(
        "turb_support.f90", text, turb_probes, DEFAULT_MANIFEST
    )


def patch_micro(text: str) -> str:
    """Returns ``micro.f90`` with the cell EOS capture (family ``EOS``)."""
    return patch_file_for_probes(
        "micro.f90", text, [DEFAULT_MANIFEST.by_family("EOS")], DEFAULT_MANIFEST
    )


PATCHES: dict[str, Callable[[str], str]] = {
    "star_utils.f90": patch_star_utils,
    "turb_support.f90": patch_turb_support,
    "micro.f90": patch_micro,
}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to patch an overlay directory or inspect probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        type=pathlib.Path,
        help="Path to <overlay>/star/private or <overlay> MESA root",
    )
    parser.add_argument(
        "--probes",
        type=pathlib.Path,
        default=DEFAULT_PROBES_PATH,
        help="Declarative probes.toml path (default: bundled probes.toml)",
    )
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help="Comma-separated probe families to instrument (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print active probe families and target files without patching",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate manifest schemas and verify anchors without writing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apply patches in memory only and print files that would change",
    )
    args = parser.parse_args(argv)
    selected = (
        {f.strip() for f in args.families.split(",") if f.strip()}
        if args.families
        else None
    )
    manifest = load_manifest(args.probes, selected)

    if args.list:
        print(f"marker={manifest.marker} version={manifest.version}")
        for p in manifest.probes:
            ftn = p.fortran
            where = f"{ftn.file}:{ftn.subroutine}" if ftn else "no-fortran-hook"
            sites = ",".join(str(s.site_id) for s in ftn.sites) if ftn else "-"
            print(
                f"{p.family}: kind={p.kind} rank={p.rank} "
                f"fields={len(p.fields)} config={len(p.config_fields)} "
                f"hook={where} sites={sites}"
            )
        return

    if args.target is None:
        parser.error("target directory required unless --list is set")

    dry = args.dry_run or args.check
    touched = patch_tree(args.target, manifest, dry_run=dry)
    verb = "checked" if args.check else ("dry-run" if dry else "patched")
    for path in touched:
        print(f"{verb} {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
