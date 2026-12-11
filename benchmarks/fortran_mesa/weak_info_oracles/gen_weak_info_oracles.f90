! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 oracle for `eval_weak_reaction_info` (rates/public/rates_lib.f90:729-768):
! the weaklib evaluation, Suzuki replacement, low-temperature blend with
! weak_lowT_rate and the special weak rates (do_ecapture), over arrays of
! reactions. Doubles are IEEE-754 hex; outputs start at a sentinel so entries
! the routine leaves untouched are visible.

program gen_weak_info_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use chem_def
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use rates_lib
   implicit none

   integer, parameter :: max_n = 64
   real(dp), parameter :: sentinel = 7.0d0
   character(len=512) :: data_dir, mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   character(len=512) :: ec_states, ec_trans
   integer :: ierr, u, n_all, i
   integer :: all_rids(max_n), all_ids(max_n)
   character(len=:), allocatable :: all_spec

   call get_environment_variable('ORACLE_DATA_DIR', data_dir)
   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(data_dir) == 0) data_dir = mesa_dir
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_weak_info_oracles.tsv'
   end if

   ierr = 0
   call const_init(data_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   ec_states = trim(data_dir) // '/star/test_suite/wd_aic/aic.states'
   ec_trans = trim(data_dir) // '/star/test_suite/wd_aic/aic.transitions'
   call rates_init('reactions.list', '', 'rate_tables', .true., .true., &
      trim(ec_states), trim(ec_trans), '', ierr)
   if (ierr /= 0) stop 'rates_init failed'
   call read_ver(data_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 eval_weak_reaction_info oracle (#1616)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') '# fflags: ' // trim(fflags_str)
   write(u, '(A)') '# columns: label, t9, yerho, eta, d_eta_dlnT, d_eta_dlnRho, use_suzuki, do_ecapture, ' // &
      'entries (reaction:lhs:rhs:ids), ierr, outputs (9 per entry: lambda, dlambda_dlnT, dlambda_dlnRho, ' // &
      'Q, dQ_dlnT, dQ_dlnRho, Qneu, dQneu_dlnT, dQneu_dlnRho)'

   ! Every reaction of reactions.list with weak isotopes (wk1, wk2), then
   ! tables with no reaction id: the pairs the special weak rates cover
   ! (aic.transitions) and a high-Z pair; then a reaction id with no table
   ! (ids = 0 and -1) and an empty entry.
   n_all = 0
   all_spec = ''
   do i = 1, rates_reaction_id_max
      if (weak_reaction_info(1, i) > 0 .and. weak_reaction_info(2, i) > 0) call add_entry(i)
   end do
   call add_raw(0, get_weak_rate_id('ne20', 'f20'))
   call add_raw(0, get_weak_rate_id('f20', 'o20'))
   call add_raw(0, get_weak_rate_id('mg24', 'na24'))
   call add_raw(0, get_weak_rate_id('fe56', 'mn56'))
   call add_raw(0, get_weak_rate_id('ni56', 'co56'))
   if (n_all >= 2) then
      call add_raw(all_rids(1), 0)
      call add_raw(all_rids(1), -1)
   end if
   call add_raw(0, 0)

   call run_grid()
   call run_edges()

   close(u)
   write(*, '(A)') 'Wrote weak_info oracle TSV cleanly.'

contains

   subroutine add_entry(ir)
      integer, intent(in) :: ir
      integer :: wid, lhs, rhs
      lhs = weak_reaction_info(1, ir)
      rhs = weak_reaction_info(2, ir)
      if (lhs > 0 .and. rhs > 0) then
         wid = get_weak_rate_id(chem_isos% name(lhs), chem_isos% name(rhs))
      else
         wid = 0
      end if
      call add_raw(ir, wid)
   end subroutine add_entry

   subroutine add_raw(ir, wid)
      integer, intent(in) :: ir, wid
      character(len=:), allocatable :: rn, ln, hn
      if (n_all >= max_n) return
      n_all = n_all + 1
      all_rids(n_all) = ir
      all_ids(n_all) = wid
      if (ir > 0) then
         rn = trim(reaction_name(ir))
      else
         rn = '-'
      end if
      if (wid > 0) then
         ln = trim(weak_lhs_nuclide_name(wid))
         hn = trim(weak_rhs_nuclide_name(wid))
      else
         ln = '-'
         hn = '-'
      end if
      if (len(all_spec) > 0) all_spec = all_spec // ','
      all_spec = all_spec // rn // ':' // ln // ':' // hn // ':' // itoa(wid)
   end subroutine add_raw

   subroutine run_case(label, n, t9, yerho, eta, deta_t, deta_rho, suz, ecap)
      character(len=*), intent(in) :: label
      integer, intent(in) :: n
      real(dp), intent(in) :: t9, yerho, eta, deta_t, deta_rho
      logical, intent(in) :: suz, ecap
      real(dp), dimension(max_n) :: lam, dlt, dlr, q, dqt, dqr, qn, dqnt, dqnr
      type(Coulomb_Info), target :: cc_t
      type(Coulomb_Info), pointer :: cc
      character(len=:), allocatable :: outs
      real(dp) :: temp, rho
      integer :: ierr, i
      lam = sentinel; dlt = sentinel; dlr = sentinel
      q = sentinel; dqt = sentinel; dqr = sentinel
      qn = sentinel; dqnt = sentinel; dqnr = sentinel
      cc => cc_t
      temp = t9 * 1d9
      rho = yerho / 0.5d0
      call coulomb_set_context(cc, temp, rho, log10(temp), log10(rho), 10d0, 20d0, 110d0)
      use_suzuki_tables = suz
      do_ecapture = ecap
      ierr = 0
      call eval_weak_reaction_info(n, all_ids, all_rids, cc, t9, yerho, &
         eta, deta_t, deta_rho, lam, dlt, dlr, q, dqt, dqr, qn, dqnt, dqnr, ierr)
      outs = ''
      do i = 1, n
         if (i > 1) outs = outs // ','
         outs = outs // to_hex(lam(i)) // ',' // to_hex(dlt(i)) // ',' // to_hex(dlr(i)) // ',' // &
            to_hex(q(i)) // ',' // to_hex(dqt(i)) // ',' // to_hex(dqr(i)) // ',' // &
            to_hex(qn(i)) // ',' // to_hex(dqnt(i)) // ',' // to_hex(dqnr(i))
      end do
      if (n == 0) outs = '-'
      write(u, '(A)') trim(label) // char(9) // to_hex(t9) // char(9) // to_hex(yerho) // char(9) // &
         to_hex(eta) // char(9) // to_hex(deta_t) // char(9) // to_hex(deta_rho) // char(9) // &
         ltoa(suz) // char(9) // ltoa(ecap) // char(9) // spec_prefix(n) // char(9) // &
         itoa(ierr) // char(9) // outs
   end subroutine run_case

   subroutine run_grid()
      real(dp) :: t9s(9), yrs(3)
      integer :: i, j, k
      character(len=64) :: lab
      t9s = [ 0.003d0, 0.012d0, 0.015d0, 0.03d0, 0.068d0, 0.1d0, 0.5d0, 3.0d0, 40.0d0 ]
      yrs = [ 1d1, 1d7, 1d10 ]
      do i = 1, size(t9s)
         do j = 1, size(yrs)
            do k = 1, 2
               write(lab, '(A,I0,A,I0,A,I0)') 'grid_', i, '_', j, '_suz', k - 1
               call run_case(trim(lab), n_all, t9s(i), yrs(j), 1.5d0, -0.3d0, 0.2d0, k == 2, .false.)
            end do
         end do
      end do
      ! Special weak rates: degenerate electrons (eval_ecapture.f90:114).
      call run_case('ecap_deg_t05', n_all, 0.5d0, 1d10, 30d0, -1.2d0, 0.4d0, .true., .true.)
      call run_case('ecap_deg_t3', n_all, 3.0d0, 1d10, 6d0, -0.8d0, 0.3d0, .false., .true.)
      call run_case('ecap_nondeg', n_all, 3.0d0, 1d7, 0.5d0, -0.8d0, 0.3d0, .true., .true.)
   end subroutine run_grid

   subroutine run_edges()
      call run_case('n0', 0, 1.0d0, 1d7, 1.5d0, -0.3d0, 0.2d0, .false., .false.)
      call run_case('yerho0', n_all, 1.0d0, 0d0, 1.5d0, -0.3d0, 0.2d0, .false., .false.)
      call run_case('n_part', 3, 0.012d0, 1d7, 1.5d0, -0.3d0, 0.2d0, .false., .false.)
   end subroutine run_edges

   function spec_prefix(n) result(s)
      integer, intent(in) :: n
      character(len=:), allocatable :: s
      integer :: i, c, p
      if (n == 0) then
         s = '-'
         return
      end if
      c = 0
      p = len(all_spec)
      do i = 1, len(all_spec)
         if (all_spec(i:i) == ',') then
            c = c + 1
            if (c == n) then
               p = i - 1
               exit
            end if
         end if
      end do
      s = all_spec(1:p)
   end function spec_prefix

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

   function ltoa(l) result(s)
      logical, intent(in) :: l
      character(len=1) :: s
      if (l) then
         s = 'T'
      else
         s = 'F'
      end if
   end function ltoa

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: iu, io
      ver = 'unknown'
      open(newunit=iu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=io)
      if (io == 0) then
         read(iu, '(A)', iostat=io) ver
         close(iu)
      end if
   end subroutine read_ver

end program gen_weak_info_oracles
