# SPDX-License-Identifier: GPL-3.0-or-later
"""Inserts step-dump ``write`` statements into MESA 26.4.1 solver sources.

Patches ``star/private/star_solver.f90`` (``#372``) and
``star/private/rsp_step.f90`` (``#963``).
The patch adds output only: it never changes an expression, a branch taken,
or the order of any arithmetic. A record is written only when the
environment variable ``SPYRES_STEPDUMP`` names an output file, and only for
the first ``SPYRES_STEPDUMP_STEPS`` (default 3) distinct model numbers of
each star, starting at model number ``SPYRES_STEPDUMP_FIRST`` when that is
set (a window later in the run). Three further variables place that window:

* ``SPYRES_STEPDUMP_NSTARS`` (default 1, valid range ``1..16``; invalid values
  stop with an error): expected number of stars (ids ``1..N``). Each star stops
  dumping once it has seen ``SPYRES_STEPDUMP_STEPS`` models, while ``DONE`` and
  ``SPYRES_STEPDUMP_STOP`` fire only once every expected star ``1..N`` has
  dumped ``SPYRES_STEPDUMP_STEPS`` models.
* ``SPYRES_STEPDUMP_OCCURRENCE`` (default 1): the window opens at the
  K-th crossing of ``SPYRES_STEPDUMP_FIRST`` by a star's model number. A
  crossing is a rise from below ``FIRST`` to it or past it, or a restart (the
  model number drops) that lands at or above ``FIRST``. A run whose model
  numbers restart (a relax phase followed by the evolve phase) crosses
  ``FIRST`` once per phase, so ``FIRST=70`` ``OCCURRENCE=2`` selects model
  70 of the second phase, and ``FIRST=1`` ``OCCURRENCE=2`` selects the first
  model of an evolve phase that restarts at model 1. Models below ``FIRST``
  are never written.
* ``SPYRES_STEPDUMP_STAGE`` (default every stage): only the process that is
  the N-th (1-based) to write a ``RUN`` record is dumped; the others write
  their ``RUN`` record and nothing else.
* ``SPYRES_STEPDUMP_STOP``: the run stops when the next model after the
  window starts, after a ``DONE`` record; nothing past that point is
  compared. Without it the run continues and ``DONE`` is written once.

Each process appends a ``RUN`` record when it opens the file, since every
``./rn`` stage is a separate process. Every floating-point value is written
as its IEEE-754 binary64 bit pattern in hexadecimal (``Z16.16``).

Records, one per line, each starting with the record type and the star id:

* ``NAMES id nvar nvar_hydro species nz name...``: once per star; the names
  of the ``nvar`` solver variables (``s% nameofvar`` for ``star_solver``,
  or ``T RSP_w erad Fr r v`` for ``rsp_step``).
* ``EQNAMES id nvar name...``: once per star; ``s% nameofequ`` for
  ``star_solver``, or ``equ_T equ_w equ_erad equ_Fr equ_r`` for ``rsp_step``.
* ``CALL id model dt residual_norm max_residual max_resid_k max_resid_j``:
  each solver call, after the initial residual evaluation
  (``star_solver.f90:274`` or ``rsp_step.f90`` ``iter == 1``).
* ``STATE id model k ...``: per zone, at the first solver call of each model.
* ``DM id model k dm``: per zone, the cell mass (g) at that call.
* ``AUX id model k Peos opacity gradT gradr grada eps_nuc mlt_vc chiRho chiT
  Cp``: per zone, quantities the ``star_solver`` equations read, at that call.
* ``RSPAUX id model k Vol Pgas Prad egas csound Cp QQ opacity Hp_face Y_face
  PII Pvsc Ptrb Chi Eq COUPL Lc Lt Uq``: per zone, freshly evaluated ``RSP``
  quantities at the first solver call of each model.
* ``EQU id model k equ(1:nvar)``: per zone, the residuals at that call.
* ``CORR id model iter correction_norm max_correction k j``: each Newton
  iteration, after ``sizeB`` (``star_solver.f90:359``).
* ``NEWTON id model iter min_corr_coeff correction_factor slope``: before
  ``adjust_correction``.
* ``FOLD id model iter fold``: start of ``adjust_correction``.
* ``TRY id model solver_iter iter alam coeff f f_target``: each trial
  coefficient of the line search.
* ``RESID id model iter coeff residual_norm max_residual k j``: after the
  residual evaluation of each accepted correction
  (``star_solver.f90:461``).
* ``RSP_TRY id model try dt R_center P_surf``: entry to each ``RSP`` retry
  attempt after initial ``eval_eqns``.
* ``RSP_RESID id model try iter conv residual_norm max_residual k j``: ``RSP``
  residual summary at ``iter >= 2`` before checking ``converged`` (``conv`` is
  ``1`` if converged, else ``0``).
* ``RSP_SOLVE id model try iter dx_norm max_dx k j``: ``RSP`` banded linear
  solve output ``DX`` before ``apply_corrections``.
* ``RSP_CORR id model try iter ezh dxxt dxxc dxxe dxxl kT kW kE kL``: ``RSP``
  undercorrection factor and max relative corrections after
  ``apply_corrections``.

Usage::

    python stepdump_patch.py <overlay>/star/private/star_solver.f90
    python stepdump_patch.py <overlay>/star/private/rsp_step.f90
"""

from __future__ import annotations

import pathlib
import sys

MARKER = "SPYRES_STEPDUMP"
HEX = "Z16.16"
# Per-zone quantities the equations read, at the first call of each model.
AUX_NAMES = (
    "Peos",
    "opacity",
    "gradT",
    "gradr",
    "grada",
    "eps_nuc",
    "mlt_vc",
    "chiRho",
    "chiT",
    "Cp",
)


def _h(name: str) -> str:
    """Returns the Fortran expression giving ``name``'s IEEE-754 bits."""
    return f"transfer({name}, 0_8)"


AUX_ITEMS = ", ".join(_h(f"s% {v}(sd_k)") for v in AUX_NAMES)
RSPAUX_NAMES = (
    "Vol",
    "Pgas",
    "Prad",
    "egas",
    "csound",
    "Cp",
    "QQ",
    "opacity",
    "Hp_face",
    "Y_face",
    "PII",
    "Pvsc",
    "Ptrb",
    "Chi",
    "Eq",
    "COUPL",
    "Lc",
    "Lt",
    "Uq",
)


def _rspaux_items(indent: int = 30) -> str:
    """Formats the 19 ``RSPAUX`` ``transfer(...)`` items within 80 columns."""
    pad = " " * indent
    items = [_h(f"s% {v}(sd_k)") for v in RSPAUX_NAMES]
    lines: list[str] = []
    for i in range(0, len(items), 2):
        chunk = ", ".join(items[i : i + 2])
        if i + 2 < len(items):
            lines.append(f"{pad}{chunk}, &\n")
        else:
            lines.append(f"{pad}{chunk}\n")
    return "".join(lines)


def _w(fmt_tail: str, tag: str, args: str, indent: int) -> str:
    """Returns a guarded ``write`` statement for one record.

    Args:
        fmt_tail: Fortran edit descriptors after the tag, id and model.
        tag: Record type.
        args: Comma-separated output items after ``s% id, s% model_number``.
        indent: Leading spaces.
    """
    pad = " " * indent
    return (
        f"{pad}sd_u = stepdump_unit(s, sd_new)\n"
        f"{pad}if (sd_u /= 0) write(sd_u,'(A,1X,I0,1X,I0{fmt_tail})') "
        f"'{tag}', s% id, s% model_number, {args}\n"
    )


# Each edit is (anchor, text, where): the anchor must occur exactly once in
# the file; ``where`` is "after" or "before" the anchor.
EDITS: list[tuple[str, str, str]] = [
    (
        "         integer :: nz, iter, max_tries, tiny_corr_cnt, i, &\n",
        "            sd_k, sd_j, &\n",
        "after",
    ),
    (
        # Solver entry, after the initial residuals (star_solver.f90:274-282).
        "            first_try = .true.\n            iter = 1\n",
        "            sd_u = stepdump_unit(s, sd_new)\n"
        "            if (sd_u /= 0) then\n"
        f"               write(sd_u,'(A,1X,I0,1X,I0,"
        f"3(1X,{HEX}),2(1X,I0))') 'CALL', s% id, s% model_number, "
        f"{_h('s% dt')}, {_h('residual_norm')}, {_h('max_residual')}, "
        "max_resid_k, max_resid_j\n"
        "               if (sd_new) then\n"
        "                  do sd_k = 1, nz\n"
        f"                     write(sd_u,'(A,1X,I0,1X,I0,"
        f"1X,I0,999(1X,{HEX}))') 'STATE', s% id, s% model_number, sd_k, "
        f"({_h('s% xh(sd_j,sd_k)')}, sd_j=1,s% nvar_hydro), "
        f"({_h('s% xa(sd_j,sd_k)')}, sd_j=1,s% species)\n"
        f"                     write(sd_u,'(A,1X,I0,1X,I0,"
        f"1X,I0,1X,{HEX})') 'DM', s% id, s% model_number, sd_k, "
        f"{_h('s% dm(sd_k)')}\n"
        f"                     write(sd_u,'(A,1X,I0,1X,I0,"
        f"1X,I0,10(1X,{HEX}))') 'AUX', s% id, s% model_number, sd_k, "
        f"{AUX_ITEMS}\n"
        f"                     write(sd_u,'(A,1X,I0,1X,I0,"
        f"1X,I0,999(1X,{HEX}))') 'EQU', s% id, s% model_number, sd_k, "
        f"({_h('s% equ(sd_j,sd_k)')}, sd_j=1,nvar)\n"
        "                  end do\n"
        "               end if\n"
        "            end if\n",
        "before",
    ),
    (
        # After the size of the scaled correction (star_solver.f90:359-364).
        "               correction_norm = abs(correction_norm)\n"
        "               max_abs_correction = abs(max_correction)\n",
        _w(
            f",1X,I0,2(1X,{HEX}),2(1X,I0)",
            "CORR",
            f"iter, {_h('correction_norm')}, {_h('max_correction')}, "
            "max_corr_k, max_corr_j",
            15,
        ),
        "before",
    ),
    (
        "               f = 0d0\n               call adjust_correction( &\n",
        _w(
            f",1X,I0,3(1X,{HEX})",
            "NEWTON",
            f"iter, {_h('min_corr_coeff')}, {_h('correction_factor')}, "
            f"{_h('slope')}",
            15,
        ),
        "before",
    ),
    (
        "            fold = f\n",
        _w(f",1X,I0,1X,{HEX}", "FOLD", f"s% solver_iter, {_h('f')}", 12),
        "after",
    ),
    (
        "               f_target = max(fold/2, fold + alf*coeff*slope)\n",
        _w(
            f",1X,I0,1X,I0,4(1X,{HEX})",
            "TRY",
            f"s% solver_iter, iter, {_h('alam')}, {_h('coeff')}, {_h('f')}, "
            f"{_h('f_target')}",
            15,
        ),
        "after",
    ),
    (
        # After the residuals of the accepted correction (star_solver.f90:461).
        "               call sizequ(s, nvar, residual_norm, max_residual, "
        "max_resid_k, max_resid_j, ierr)\n"
        "               if (ierr /= 0) then\n"
        "                  call oops('sizequ returned ierr')\n"
        "                  exit iter_loop\n"
        "               end if\n",
        _w(
            f",1X,I0,3(1X,{HEX}),2(1X,I0)",
            "RESID",
            f"iter, {_h('coeff')}, {_h('residual_norm')}, "
            f"{_h('max_residual')}, max_resid_k, max_resid_j",
            15,
        ),
        "after",
    ),
]

# Module procedure appended before ``end module star_solver``. It opens the
# output file on first use and decides, per star and model number, whether a
# record is written; it touches no solver state.
HELPER = f"""
      integer function stepdump_unit(s, new_model, write_names) result(u)
         ! Output unit for step-dump records, or 0 when none is written
         ! (newunit= returns negative units, never 0).
         ! new_model is true on the first call for a model of this star.
         ! Added by the {MARKER} overlay: no arithmetic of the solver.
         type (star_info), pointer :: s
         logical, intent(out) :: new_model
         logical, intent(in), optional :: write_names
         integer, parameter :: max_ids = 16
         integer, save :: unit = 0, nmax = 3, first_model = -huge(1)
         integer, save :: occurrence = 1, stage = 0, my_stage = 1, nstars = 1
         logical, save :: initialised = .false., stop_when_done = .false.
         logical, save :: done_written = .false.
         integer, save :: nseen(max_ids) = 0, last_model(max_ids) = -1
         integer, save :: prev_model(max_ids) = -huge(1)
         integer, save :: crossings(max_ids) = 0
         logical, save :: named(max_ids) = .false.
         logical, save :: finished(max_ids) = .false.
         logical :: do_names
         character(len=1024) :: path
         character(len=8) :: line
         integer :: st, i, cu
         new_model = .false.
         u = 0
         if (.not. initialised) then
            initialised = .true.
            call get_environment_variable('{MARKER}', path, status=st)
            if (st == 0 .and. len_trim(path) > 0) then
               ! Number of this process among those writing to the file:
               ! one more than the RUN records already in it.
               open(newunit=cu, file=trim(path), status='old', &
                  action='read', iostat=st)
               if (st == 0) then
                  do
                     read(cu, '(A)', iostat=st) line
                     if (st /= 0) exit
                     if (trim(line) == 'RUN') my_stage = my_stage + 1
                  end do
                  close(cu)
               end if
               ! Append: each ./rn stage is a separate process.
               open(newunit=unit, file=trim(path), status='unknown', &
                  position='append', action='write')
               write(unit, '(A)') 'RUN'
               flush(unit)
               call get_environment_variable('{MARKER}_STEPS', path, &
                  status=st)
               if (st == 0 .and. len_trim(path) > 0) read(path, *) nmax
               call get_environment_variable('{MARKER}_NSTARS', path, &
                  status=st)
               if (st /= 1) then
                  if (st /= 0 .or. len_trim(path) == 0) &
                     error stop 'SPYRES_STEPDUMP_NSTARS: invalid value'
                  if (verify(trim(adjustl(path)), '+-0123456789') /= 0) &
                     error stop 'SPYRES_STEPDUMP_NSTARS: invalid integer'
                  read(path, *, iostat=st) nstars
                  if (st /= 0 .or. nstars < 1 .or. nstars > max_ids) &
                     error stop 'SPYRES_STEPDUMP_NSTARS: must be in 1..16'
               end if
               call get_environment_variable('{MARKER}_FIRST', path, &
                  status=st)
               if (st == 0 .and. len_trim(path) > 0) read(path, *) first_model
               call get_environment_variable('{MARKER}_OCCURRENCE', path, &
                  status=st)
               if (st == 0 .and. len_trim(path) > 0) read(path, *) occurrence
               call get_environment_variable('{MARKER}_STAGE', path, &
                  status=st)
               if (st == 0 .and. len_trim(path) > 0) read(path, *) stage
               call get_environment_variable('{MARKER}_STOP', path, &
                  status=st)
               stop_when_done = st == 0 .and. len_trim(path) > 0
            end if
         end if
         if (unit == 0 .or. s% id < 1 .or. s% id > max_ids) return
         if (done_written) return
         ! Optional stage: only the stage-th process writes records.
         if (stage > 0 .and. my_stage /= stage) return
         ! Optional window: the occurrence-th crossing of
         ! SPYRES_STEPDUMP_FIRST opens it. A crossing is a rise of the
         ! model number from below it, or a restart (the model number
         ! drops, as when a relax phase is followed by the evolve phase)
         ! that lands at or above it; models before
         ! SPYRES_STEPDUMP_FIRST are skipped.
         if (s% model_number /= prev_model(s% id)) then
            if (s% model_number >= first_model .and. &
                  (prev_model(s% id) < first_model .or. &
                   s% model_number < prev_model(s% id))) &
               crossings(s% id) = crossings(s% id) + 1
            prev_model(s% id) = s% model_number
         end if
         if (crossings(s% id) < occurrence .and. first_model > -huge(1)) &
            return
         if (s% model_number < first_model) return
         if (.not. finished(s% id) .and. &
               s% model_number /= last_model(s% id)) then
            if (nseen(s% id) >= nmax) then
               finished(s% id) = .true.
            else
               nseen(s% id) = nseen(s% id) + 1
               last_model(s% id) = s% model_number
               new_model = .true.
            end if
         end if
         if (finished(s% id)) then
            ! The requested models for this star are dumped. Emit DONE and
            ! optionally stop only once every expected star 1..nstars has
            ! dumped nmax models.
            if (all(nseen(1:nstars) >= nmax)) then
               if (.not. done_written) then
                  done_written = .true.
                  write(unit, '(A)') 'DONE'
                  flush(unit)
               end if
               if (stop_when_done) &
                  stop 'SPYRES_STEPDUMP: requested models dumped'
            end if
            return
         end if
         do_names = .true.
         if (present(write_names)) do_names = write_names
         if (do_names .and. .not. named(s% id)) then
            named(s% id) = .true.
            write(unit, '(A,1X,I0,4(1X,I0),999(1X,A))') 'NAMES', s% id, &
               s% nvar_total, s% nvar_hydro, s% species, s% nz, &
               (trim(s% nameofvar(i)), i=1,s% nvar_total)
            write(unit, '(A,1X,I0,1X,I0,999(1X,A))') 'EQNAMES', s% id, &
               s% nvar_total, (trim(s% nameofequ(i)), i=1,s% nvar_total)
         end if
         u = unit
      end function stepdump_unit

"""

END_ANCHOR = "      end module star_solver\n"
RSP_END_ANCHOR = "      end module rsp_step\n"

RSP_EDITS: list[tuple[str, str, str]] = [
    (
        "      use utils_lib, only: is_bad\n",
        "      use star_solver, only: stepdump_unit\n",
        "after",
    ),
    (
        "         logical :: converged, dbg_msg, trace\n"
        "         include 'formats'\n",
        "         logical :: sd_new\n"
        "         integer :: sd_u, sd_k, sd_j, sd_conv, sd_max_k, sd_max_j\n"
        "         logical, save :: sd_rsp_named(16) = .false.\n"
        "         real(dp) :: sd_norm, sd_max\n",
        "before",
    ),
    (
        "               if (iter == iter_for_dfridr) call check_partial()\n"
        "               if (converged) then\n",
        "               if (iter == 1) then\n"
        "                  sd_u = stepdump_unit(s, sd_new, .false.)\n"
        "                  if (sd_u /= 0) then\n"
        "                     if (.not. sd_rsp_named(s% id)) then\n"
        "                        sd_rsp_named(s% id) = .true.\n"
        "                        write(sd_u, '(A,1X,I0,1X,A,1X,I0,1X,A)') &\n"
        "                           'NAMES', s% id, '6 6 0', nz, &\n"
        "                           'T RSP_w erad Fr r v'\n"
        "                        write(sd_u, '(A,1X,I0,1X,A)') &\n"
        "                           'EQNAMES', s% id, &\n"
        "                           '5 equ_T equ_w equ_erad equ_Fr equ_r'\n"
        "                     end if\n"
        "                     call stepdump_rsp_stats(nz, HR, .true., &\n"
        "                        sd_norm, sd_max, sd_max_k, sd_max_j)\n"
        f"                     write(sd_u, '(A,1X,I0,1X,I0,3(1X,{HEX}),"
        "2(1X,I0))') &\n"
        "                        'CALL', s% id, s% model_number, &\n"
        "                        transfer(s% dt, 0_8), &\n"
        "                        transfer(sd_norm, 0_8), &\n"
        "                        transfer(sd_max, 0_8), &\n"
        "                        sd_max_k, sd_max_j\n"
        "                     if (sd_new) then\n"
        "                        do sd_k = 1, nz\n"
        "                           write(sd_u, '(A,1X,I0,1X,I0,1X,I0,"
        f"6(1X,{HEX}))') &\n"
        "                              'STATE', s% id, s% model_number, &\n"
        "                              sd_k, transfer(s% T(sd_k), 0_8), &\n"
        "                              transfer(s% RSP_w(sd_k), 0_8), &\n"
        "                              transfer(s% erad(sd_k), 0_8), &\n"
        "                              transfer(s% Fr(sd_k), 0_8), &\n"
        "                              transfer(s% r(sd_k), 0_8), &\n"
        "                              transfer(s% v(sd_k), 0_8)\n"
        "                           write(sd_u, '(A,1X,I0,1X,I0,1X,I0,"
        f"1X,{HEX})') &\n"
        "                              'DM', s% id, s% model_number, sd_k, &\n"
        "                              transfer(s% dm(sd_k), 0_8)\n"
        "                           write(sd_u, '(A,1X,I0,1X,I0,1X,I0,"
        f"19(1X,{HEX}))') &\n"
        "                              'RSPAUX', s% id, s% model_number, &\n"
        "                              sd_k, &\n"
        + _rspaux_items(30)
        + "                           sd_j = 1 + 5*(nz - sd_k)\n"
        "                           write(sd_u, '(A,1X,I0,1X,I0,1X,I0,"
        f"5(1X,{HEX}))') &\n"
        "                              'EQU', s% id, s% model_number, &\n"
        "                              sd_k, &\n"
        "                              transfer(-HR(sd_j + 1), 0_8), &\n"
        "                              transfer(-HR(sd_j + 2), 0_8), &\n"
        "                              transfer(-HR(sd_j + 3), 0_8), &\n"
        "                              transfer(-HR(sd_j + 4), 0_8), &\n"
        "                              transfer(-HR(sd_j + 5), 0_8)\n"
        "                        end do\n"
        "                     end if\n"
        "                     write(sd_u, '(A,1X,I0,1X,I0,1X,I0,"
        f"3(1X,{HEX}))') &\n"
        "                        'RSP_TRY', s% id, s% model_number, &\n"
        "                        num_tries, transfer(s% dt, 0_8), &\n"
        "                        transfer(s% R_center, 0_8), &\n"
        "                        transfer(P_surf, 0_8)\n"
        "                  end if\n"
        "               else\n"
        "                  sd_u = stepdump_unit(s, sd_new, .false.)\n"
        "                  if (sd_u /= 0) then\n"
        "                     call stepdump_rsp_stats(nz, HR, .true., &\n"
        "                        sd_norm, sd_max, sd_max_k, sd_max_j)\n"
        "                     sd_conv = 0\n"
        "                     if (converged) sd_conv = 1\n"
        "                     write(sd_u, '(A,1X,I0,1X,I0,3(1X,I0),"
        f"2(1X,{HEX}),2(1X,I0))') &\n"
        "                        'RSP_RESID', s% id, s% model_number, &\n"
        "                        num_tries, iter, sd_conv, &\n"
        "                        transfer(sd_norm, 0_8), &\n"
        "                        transfer(sd_max, 0_8), sd_max_k, sd_max_j\n"
        "                  end if\n"
        "               end if\n",
        "before",
    ),
    (
        "               call solve_for_corrections(s,iter)\n",
        "               sd_u = stepdump_unit(s, sd_new, .false.)\n"
        "               if (sd_u /= 0) then\n"
        "                  call stepdump_rsp_stats(nz, DX, .false., &\n"
        "                     sd_norm, sd_max, sd_max_k, sd_max_j)\n"
        f"                  write(sd_u, '(A,1X,I0,1X,I0,2(1X,I0),2(1X,{HEX}),"
        "2(1X,I0))') &\n"
        "                     'RSP_SOLVE', s% id, s% model_number, &\n"
        "                     num_tries, iter, transfer(sd_norm, 0_8), &\n"
        "                     transfer(sd_max, 0_8), sd_max_k, sd_max_j\n"
        "               end if\n",
        "after",
    ),
    (
        "               call apply_corrections(s, &\n"
        "                  DXH,DXXT,DXXC,DXXE,DXXL,"
        "EZH,kT_max,kW_max,kE_max,kL_max)\n",
        "               sd_u = stepdump_unit(s, sd_new, .false.)\n"
        "               if (sd_u /= 0) then\n"
        "                  write(sd_u, '(A,1X,I0,1X,I0,2(1X,I0),"
        f"5(1X,{HEX}),4(1X,I0))') &\n"
        "                     'RSP_CORR', s% id, s% model_number, &\n"
        "                     num_tries, iter, transfer(EZH, 0_8), &\n"
        "                     transfer(DXXT, 0_8), transfer(DXXC, 0_8), &\n"
        "                     transfer(DXXE, 0_8), transfer(DXXL, 0_8), &\n"
        "                     kT_max, kW_max, kE_max, kL_max\n"
        "               end if\n",
        "after",
    ),
]

RSP_HELPER = f"""
      subroutine stepdump_rsp_stats(nz, vec, negate, &
            norm_val, max_val, max_k, max_j)
         ! Read-only norm and argmax over RSP 5-equation vectors.
         ! Added by the {MARKER} overlay: no arithmetic of the solver.
         integer, intent(in) :: nz
         real(dp), intent(in) :: vec(:)
         logical, intent(in) :: negate
         real(dp), intent(out) :: norm_val, max_val
         integer, intent(out) :: max_k, max_j
         integer :: sd_k, sd_i, sd_j
         real(dp) :: sd_v, sum_sq
         sum_sq = 0d0
         max_val = 0d0
         max_k = -1
         max_j = -1
         do sd_k = 1, nz
            sd_i = nz + 1 - sd_k
            do sd_j = 1, NV
               sd_v = vec(1 + NV*(sd_i - 1) + sd_j)
               if (negate) sd_v = -sd_v
               sum_sq = sum_sq + sd_v*sd_v
               if (abs(sd_v) > abs(max_val)) then
                  max_val = sd_v
                  max_k = sd_k
                  max_j = sd_j
               end if
            end do
         end do
         if (nz > 0) then
            norm_val = sqrt(sum_sq / dble(NV * nz))
         else
            norm_val = 0d0
         end if
      end subroutine stepdump_rsp_stats

"""


def patch_text(text: str) -> str:
    """Returns ``text`` with the step-dump records inserted.

    Args:
        text: Contents of upstream ``star/private/star_solver.f90``.

    Returns:
        The patched source.

    Raises:
        ValueError: If an anchor does not occur exactly once, or the file is
            already patched.
    """
    if MARKER in text:
        raise ValueError("star_solver.f90 is already patched")
    for anchor, insert, where in EDITS:
        count = text.count(anchor)
        if count != 1:
            raise ValueError(f"anchor found {count} times:\n{anchor}")
        new = anchor + insert if where == "after" else insert + anchor
        text = text.replace(anchor, new)
    public_anchor = "      public :: solver\n"
    if public_anchor in text:
        text = text.replace(
            public_anchor, "      public :: solver, stepdump_unit\n", 1
        )
    # Every routine that writes a record declares the flag it passes.
    text = _declare_flags(text)
    if text.count(END_ANCHOR) != 1:
        raise ValueError("end module anchor not unique")
    return text.replace(END_ANCHOR, HELPER + END_ANCHOR)


def patch_rsp_text(text: str) -> str:
    """Returns ``text`` with the ``RSP`` step-dump records inserted.

    Args:
        text: Contents of upstream ``star/private/rsp_step.f90``.

    Returns:
        The patched source.

    Raises:
        ValueError: If an anchor does not occur exactly once, or the file is
            already patched.
    """
    if MARKER in text:
        raise ValueError("rsp_step.f90 is already patched")
    for anchor, insert, where in RSP_EDITS:
        count = text.count(anchor)
        if count != 1:
            raise ValueError(f"anchor found {count} times:\n{anchor}")
        new = anchor + insert if where == "after" else insert + anchor
        text = text.replace(anchor, new)
    if text.count(RSP_END_ANCHOR) != 1:
        raise ValueError("rsp_step end module anchor not unique")
    return text.replace(RSP_END_ANCHOR, RSP_HELPER + RSP_END_ANCHOR)


def _declare_flags(text: str) -> str:
    """Declares ``sd_new`` and ``sd_u`` in ``do_solver``, the host of every
    record site."""
    anchor = (
        "         integer :: nz, iter, max_tries, tiny_corr_cnt, i, &\n"
        "            sd_k, sd_j, &\n"
    )
    if text.count(anchor) != 1:
        raise ValueError("do_solver declaration anchor not unique")
    return text.replace(
        anchor,
        "         logical :: sd_new\n         integer :: sd_u\n" + anchor,
    )


def main() -> None:
    """CLI entry point."""
    path = pathlib.Path(sys.argv[1])
    raw = path.read_text(encoding="utf-8")
    patched = (
        patch_rsp_text(raw) if path.name == "rsp_step.f90" else patch_text(raw)
    )
    path.write_text(patched, encoding="utf-8")
    print(f"patched {path}")


if __name__ == "__main__":
    main()
