! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 byte oracles for the formatted file writers of
! `utils/public/utils_lib.f90` (`append_line`, `append_data`,
! `append_data_filter_badnums`) from compiled `libutils.a` (#1157).
!
! Each case calls the writers on a file in `build/`, then records the
! returned `ierr` and every byte of the file as hexadecimal. The cases
! cover format reversion, `-fno-sign-zero` (the flag `libutils.a` is built
! with), NaN and Inf under `E`, `ES`, `D`, `F` and `G` editing, the `-1d99`
! substitution, appending after initializing, `n = 0` on an existing file,
! and an unopenable path.

program gen_utils_append_oracles
   use, intrinsic :: iso_fortran_env, only: compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
      ieee_positive_inf, ieee_negative_inf
   use const_def, only: dp
   use utils_lib, only: append_line, append_data, append_data_filter_badnums
   implicit none

   character(len=256) :: out_path, fname, fmt
   integer :: u, ierr
   real(dp) :: qnan, pinf, ninf
   real(dp) :: v4(4), v5(5), v7(7), v0(0)

   call get_command_argument(1, out_path)
   qnan = ieee_value(1.0_dp, ieee_quiet_nan)
   pinf = ieee_value(1.0_dp, ieee_positive_inf)
   ninf = ieee_value(1.0_dp, ieee_negative_inf)

   open(newunit=u, file=trim(out_path), status='replace', action='write')
   write(u, '(A)') '# MESA 26.4.1 utils_lib formatted file writer byte oracles (#1157)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') '# compiler: ' // trim(compiler_version())
   write(u, '(A)') '# Row schema: case<TAB>ierr<TAB>file bytes as hex (- when empty, absent when the file does not exist)'

   ! 1. append_line, initialize, ES with reversion (one record per value).
   fname = 'build/line_es.txt'
   v4 = [1.0_dp, -2.5_dp, 0.0_dp, -0.0_dp]
   fmt = '(1pes26.16e3)'
   call append_line(4, v4, fname, fmt, .true., ierr)
   call record('line_es_init', fname, ierr)
   ! 2. append_line, append, grouped reversion over five values.
   v5 = [1.0e-300_dp, -1.0e300_dp, 3.0_dp, -1.0e-9_dp, 7.25_dp]
   fmt = '(3(1pe24.16,1x))'
   call append_line(5, v5, fname, fmt, .false., ierr)
   call record('line_es_append', fname, ierr)
   ! 3. append_data, initialize, F editing with -fno-sign-zero and specials.
   fname = 'build/data_f.txt'
   v7 = [-1.0e-9_dp, 123.456789_dp, qnan, pinf, ninf, -0.0_dp, 1.0e20_dp]
   fmt = '(f12.6)'
   call append_data(7, v7, fname, fmt, .true., ierr)
   call record('data_f_init', fname, ierr)
   ! 4. append_data, append, G editing.
   fmt = '(1pg24.16e3)'
   call append_data(7, v7, fname, fmt, .false., ierr)
   call record('data_g_append', fname, ierr)
   ! 5. append_data_filter_badnums, initialize, D editing.
   fname = 'build/filter_d.txt'
   fmt = '(1pd26.16)'
   call append_data_filter_badnums(7, v7, fname, fmt, .true., ierr)
   call record('filter_d_init', fname, ierr)
   ! 6. append_data_filter_badnums, append, F editing.
   fmt = '(f12.3)'
   call append_data_filter_badnums(7, v7, fname, fmt, .false., ierr)
   call record('filter_f_append', fname, ierr)
   ! 7. append_data with n = 0 and initialize on an existing file.
   fmt = '(1pes26.16e3)'
   call append_data(0, v0, fname, fmt, .true., ierr)
   call record('data_n0_init_existing', fname, ierr)
   ! 8. append_line with n = 0 and initialize on an existing file.
   call append_line(0, v0, fname, fmt, .true., ierr)
   call record('line_n0_init_existing', fname, ierr)
   ! 9. append_data with n = 0, initialize, on a missing file.
   fname = 'build/data_n0_new.txt'
   call append_data(0, v0, fname, fmt, .true., ierr)
   call record('data_n0_init_new', fname, ierr)
   ! 10. A path whose directory does not exist.
   fname = 'build/no_such_dir/x.txt'
   call append_data(4, v4, fname, fmt, .true., ierr)
   call record('data_bad_path', fname, ierr)

   close(u)

contains

   subroutine record(case_name, path, ierr_in)
      character(len=*), intent(in) :: case_name, path
      integer, intent(in) :: ierr_in
      integer :: fu, sz, i, ios
      logical :: ex
      character(len=:), allocatable :: buf, hex
      character(len=16), parameter :: H = '0123456789ABCDEF'
      integer :: b
      inquire(file=trim(path), exist=ex, size=sz)
      if (.not. ex) then
         write(u, '(A,A,I0,A)') trim(case_name), char(9), merge(1, 0, ierr_in /= 0), char(9) // 'absent'
         return
      end if
      if (sz <= 0) then
         write(u, '(A,A,I0,A)') trim(case_name), char(9), merge(1, 0, ierr_in /= 0), char(9) // '-'
         return
      end if
      allocate(character(len=sz) :: buf)
      allocate(character(len=2*sz) :: hex)
      open(newunit=fu, file=trim(path), access='stream', form='unformatted', &
         action='read', status='old', iostat=ios)
      read(fu, iostat=ios) buf
      close(fu)
      do i = 1, sz
         b = iachar(buf(i:i))
         hex(2*i-1:2*i) = H(b/16+1:b/16+1) // H(mod(b,16)+1:mod(b,16)+1)
      end do
      write(u, '(A,A,I0,A,A)') trim(case_name), char(9), merge(1, 0, ierr_in /= 0), char(9), hex
   end subroutine record

end program gen_utils_append_oracles
