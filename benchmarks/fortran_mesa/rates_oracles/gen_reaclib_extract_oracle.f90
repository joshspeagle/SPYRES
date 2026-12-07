! SPDX-License-Identifier: GPL-3.0-or-later
! Dump what `do_read_reaclib` (rates/private/reaclib_input.f90) parses from a
! REACLIB file and what `extract_rates_from_reaclib` builds from it, as left in
! `reaclib` and `reaclib_rates` after `rates_init` of MESA 26.4.1 (#1301).
! Usage: gen_reaclib_extract_oracle <out.tsv> <reaclib file relative to data/rates_data>
! <cache dir>. Doubles are written as IEEE-754 hex.

program gen_reaclib_extract_oracle
   use, intrinsic :: iso_fortran_env, only: int64
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use rates_lib, only: rates_init
   use reaclib_input, only: reaclib, nreaclib, neutrino_Q
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, ec_states, ec_trans, rfile, cdir
   integer :: ierr, u, i
   real(dp) :: b1(7), b2(7)

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_command_argument(1, out_path)
   call get_command_argument(2, rfile)
   call get_command_argument(3, cdir)
   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   ec_states = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.states'
   ec_trans = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.transitions'
   call rates_init('reactions.list', trim(rfile), 'rate_tables', .true., .true., &
      trim(ec_states), trim(ec_trans), trim(cdir), ierr)
   if (ierr /= 0) stop 'rates_init failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 reaclib parse and extract oracle (#1301)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# nreaclib: ' // itoa(nreaclib)
   write(u, '(A)') '# nreactions: ' // itoa(reaclib_rates% nreactions)
   write(u, '(A)') '# num_from_weaklib: ' // itoa(reaclib_rates% num_from_weaklib)
   write(u, '(A)') 'section' // char(9) // 'i' // char(9) // 'fields'
   do i = 1, nreaclib
      write(u, '(A)') 'parsed' // char(9) // itoa(i) // char(9) // itoa(reaclib% chapter(i)) // &
         char(9) // trim_join(reaclib% species(:,i)) // char(9) // trim(reaclib% label(i)) // &
         char(9) // '[' // reaclib% reaction_flag(i) // ']' // char(9) // '[' // reaclib% reverse_flag(i) // ']' // &
         char(9) // to_hex(reaclib% Qvalue(i)) // char(9) // hexlist(reaclib% coefficients(:,i))
   end do
   do i = 1, reaclib_rates% nreactions
      write(u, '(A)') 'rate' // char(9) // itoa(i) // char(9) // itoa(reaclib_rates% chapter(i)) // &
         char(9) // trim(reaclib_rates% reaction_handle(i)) // char(9) // trim(reaclib_rates% reverse_handle(i)) // &
         char(9) // '[' // reaclib_rates% reaction_flag(i) // ']' // char(9) // itoa(reaclib_rates% category(i)) // &
         char(9) // ilist(reaclib_rates% pspecies(:,i)) // char(9) // to_hex(reaclib_rates% Q(i)) // &
         char(9) // to_hex(reaclib_rates% Qneu(i)) // char(9) // hexlist(reaclib_rates% coefficients(:,i))
   end do
   write(u, '(A)') 'network' // char(9) // itoa(reaclib_rates% nchapters_included) // char(9) // &
      ilist(reaclib_rates% chapters_present) // char(9) // ilist(reaclib_rates% bookmarks(1,:)) // &
      char(9) // ilist(reaclib_rates% bookmarks(2,:))
   do i = 1, reaclib_rates% nreactions
      write(u, '(A)') 'weight' // char(9) // itoa(i) // char(9) // to_hex(reaclib_rates% weight(i)) // &
         char(9) // to_hex(reaclib_rates% weight_reverse(i))
   end do
   do i = 1, reaclib_rates% num_from_weaklib
      write(u, '(A)') 'weaklib' // char(9) // itoa(i) // char(9) // itoa(reaclib_rates% weaklib_ids(i)) // &
         char(9) // merge('T', 'F', reaclib_rates% also_in_reaclib(i))
   end do
   b1 = [0.0d0, 7.0d0, 10.0d0, 28.296d0, 92.162d0, 0.5d0, 100.0d0]
   b2 = [3.0d0, 8.5d0, 12.804d0, 30.0d0, 91.0d0, 2.5d0, 100.1d0]
   do i = 1, 7
      write(u, '(A)') 'neutrino_q' // char(9) // itoa(i) // char(9) // to_hex(b1(i)) // char(9) // &
         to_hex(b2(i)) // char(9) // to_hex(neutrino_Q(b1(i), b2(i)))
   end do
   close(u)
   write(*, '(A)') 'Wrote reaclib extract oracle.'

contains

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

   function ilist(a) result(s)
      integer, intent(in) :: a(:)
      character(len=:), allocatable :: s
      integer :: k
      s = itoa(a(1))
      do k = 2, size(a)
         s = s // ',' // itoa(a(k))
      end do
   end function ilist

   function trim_join(a) result(s)
      character(len=*), intent(in) :: a(:)
      character(len=:), allocatable :: s
      integer :: k
      s = '[' // trim(a(1)) // ']'
      do k = 2, size(a)
         s = s // ',[' // trim(a(k)) // ']'
      end do
   end function trim_join

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   function hexlist(a) result(s)
      real(dp), intent(in) :: a(:)
      character(len=:), allocatable :: s
      integer :: k
      s = to_hex(a(1))
      do k = 2, size(a)
         s = s // ',' // to_hex(a(k))
      end do
   end function hexlist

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

end program gen_reaclib_extract_oracle
