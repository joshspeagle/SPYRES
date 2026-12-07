! SPDX-License-Identifier: GPL-3.0-or-later
! Dump `data(1:4, :, :, 1:3)` of a `weaklib_rate_table` before and after
! `setup` (rates/private/weaklib_tables.f90: `setup_weaklib_table`,
! `create_pm_T9_interpolant`, `create_bicubic_interpolant`) for both values
! of `weak_bicubic`, and the factors/values of the bicubic evaluation
! (`interpolate_weaklib_table`) of MESA 26.4.1 (#1301).
! Doubles are written as IEEE-754 hex.

program gen_weaklib_setup_oracle
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def, only: weak_bicubic
   use weaklib_tables
   implicit none

   integer, parameter :: nt = 6, ny = 5
   real(dp), parameter :: t9s(nt) = [0.01_dp, 0.1_dp, 0.2_dp, 0.5_dp, 1.0_dp, 3.0_dp]
   real(dp), parameter :: lyr(ny) = [1.0_dp, 2.0_dp, 3.0_dp, 4.5_dp, 6.0_dp]
   character(len=512) :: mesa_dir, out_path, mesa_ver, sdk_ver
   integer :: ierr, u, mode, ii, k, m, j
   type(weaklib_rate_table) :: tab
   real(dp) :: x
   real(dp) :: ev_t9(4), ev_y(4)
   real(dp) :: lam, dlt, dlr, qn, dqt, dqr

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_weaklib_setup_oracle.tsv'
   end if
   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 weaklib setup oracle (#1301)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# grid: nt=6 ny=5 (T9s and lYeRhos as in this driver)'
   write(u, '(A)') 'kind' // char(9) // 'mode' // char(9) // 'ii' // char(9) // 'k' // char(9) // &
      'm' // char(9) // 'comp' // char(9) // 'hex'

   do mode = 0, 1
      weak_bicubic = (mode == 1)
      tab = weaklib_rate_table(t9s, lyr)
      do ii = 1, 3
         do m = 1, ny
            do k = 1, nt
               ! deterministic non-monotone input
               x = sin(1.3_dp*k + 0.7_dp*m + 2.1_dp*ii) * (1.0_dp + 0.1_dp*k*m) - 0.5_dp*ii
               tab% data(1,k,m,ii) = x
               tab% data(2:4,k,m,ii) = 0.0_dp
               call row('in', mode, ii, k, m, 1, x)
            end do
         end do
      end do
      call tab% setup(ierr)
      if (ierr /= 0) stop 'setup failed'
      do ii = 1, 3
         do m = 1, ny
            do k = 1, nt
               do j = 1, 4
                  call row('out', mode, ii, k, m, j, tab% data(j,k,m,ii))
               end do
            end do
         end do
      end do
      ! interpolate (weaklib_tables.f90:185-266) on the set-up table
      ev_t9 = [0.05_dp, 0.3_dp, 0.75_dp, 2.0_dp]
      ev_y = [1.5_dp, 2.5_dp, 4.0_dp, 5.0_dp]
      do k = 1, 4
         call tab% interpolate(ev_t9(k), ev_y(k), lam, dlt, dlr, qn, dqt, dqr, ierr)
         if (ierr /= 0) stop 'interpolate failed'
         call row('ev_t9', mode, 0, k, 0, 0, ev_t9(k))
         call row('ev_ly', mode, 0, k, 0, 0, ev_y(k))
         call row('lambda', mode, 0, k, 0, 0, lam)
         call row('dlambda_dlnT', mode, 0, k, 0, 0, dlt)
         call row('dlambda_dlnRho', mode, 0, k, 0, 0, dlr)
         call row('Qneu', mode, 0, k, 0, 0, qn)
         call row('dQneu_dlnT', mode, 0, k, 0, 0, dqt)
         call row('dQneu_dlnRho', mode, 0, k, 0, 0, dqr)
      end do
   end do
   weak_bicubic = .false.
   close(u)
   write(*, '(A)') 'Wrote weaklib setup oracle.'

contains

   subroutine row(kind, mode_, ii_, k_, m_, comp, val)
      character(len=*), intent(in) :: kind
      integer, intent(in) :: mode_, ii_, k_, m_, comp
      real(dp), intent(in) :: val
      integer(int64) :: bits
      character(len=18) :: h
      bits = transfer(val, 0_int64)
      write(h, '("0x", Z16.16)') bits
      write(u, '(A,5(A,I0),A,A)') trim(kind), char(9), mode_, char(9), ii_, char(9), k_, char(9), &
         m_, char(9), comp, char(9), h
   end subroutine row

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

end program gen_weaklib_setup_oracle
