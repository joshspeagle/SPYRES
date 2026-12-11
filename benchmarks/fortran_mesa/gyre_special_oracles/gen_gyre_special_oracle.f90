! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE special_m factorial oracle, linked against MESA 26.4.1's libgyre.a:
! factorial(n) = GAMMA(REAL(n+1, RD)) as compiled in special_m.o, which
! calls the C library's tgamma (glibc 2.39 on the reference host). Rows:
!   F n f          factorial(n) for n = -3..200 and a few large n
!   G x g          GAMMA(x) on inputs computed at run time (no constant
!                  folding), covering every branch of glibc's tgamma
! (values as Z16.16).

program gen_gyre_special_oracle
   use forum_m, only: RD
   use special_m, only: factorial
   use ISO_FORTRAN_ENV, only: compiler_version
   implicit none

   character(len=512) :: out_path, ver_path, ver_str, sdk_str
   integer :: iout = 20, iver, n, i
   integer, parameter :: big_n(4) = [255, 1000, 2147483646, 2147483647]
   real(RD) :: x
   character(len=16) :: hbuf
   character(len=16), parameter :: hex_x(20) = [character(len=16) :: &
      '0000000000000000', '8000000000000000', '7FF0000000000000', &
      'FFF0000000000000', '7FF8000000000000', '7FF4000000000000', &
      '3CA0000000000000', 'BCA0000000000000', '0000000000000001', &
      '8000000000000001', '4065800000000000', '40657FFFFFFFFFFF', &
      'C067000000000000', 'C066FFFFFFFFFFFF', '7FEFFFFFFFFFFFFF', &
      'FFEFFFFFFFFFFFFF', '3FE0000000000000', '3FF8000000000000', &
      '401A000000000000', '4028000000000000']

   call get_command_argument(1, out_path)
   call get_command_argument(2, ver_path)
   open (newunit=iver, file=trim(ver_path), status='old', action='read')
   read (iver, '(A)') ver_str
   close (iver)
   call get_environment_variable('MESASDK_VERSION', sdk_str)

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A)') '# MESA version: ', trim(ver_str)
   write (iout, '(A,A)') '# compiler: ', compiler_version()
   write (iout, '(A,A)') '# MESA SDK: ', trim(sdk_str)
   write (iout, '(A)') '# GYRE special_m factorial / GAMMA oracle (libgyre.a); rows F/G, see README.md'

   do n = -3, 200
      write (iout, '(A,1X,I0,1X,Z16.16)') 'F', n, factorial(n)
   end do
   do i = 1, SIZE(big_n)
      write (iout, '(A,1X,I0,1X,Z16.16)') 'F', big_n(i), factorial(big_n(i))
   end do

   do i = 1, SIZE(hex_x)
      hbuf = hex_x(i)
      read (hbuf, '(Z16)') x
      call put_g(x)
   end do
   ! Run-time grids: x = -195 + 0.0937*i crosses every branch (negative
   ! non-integers, (0, 0.5), [0.5, 1.5], (1.5, 6.5), [6.5, 12), >= 12, >= 172).
   do i = 0, 4200
      x = -195._RD + 0.0937_RD*REAL(i, RD)
      call put_g(x)
   end do
   ! Small arguments around the 0.5, 1.5, 6.5 and 12 boundaries and tiny x.
   do i = -40, 40
      call put_g(0.5_RD + 1.e-3_RD*REAL(i, RD))
      call put_g(1.5_RD + 1.e-3_RD*REAL(i, RD))
      call put_g(6.5_RD + 1.e-3_RD*REAL(i, RD))
      call put_g(12._RD + 1.e-3_RD*REAL(i, RD))
      call put_g(2._RD**(-i-20))
      call put_g(-(2._RD**(-i-20)))
   end do
   close (iout)

contains

   subroutine put_g(x)
      real(RD), intent(in) :: x
      write (iout, '(A,1X,Z16.16,1X,Z16.16)') 'G', x, GAMMA(x)
   end subroutine put_g

end program gen_gyre_special_oracle
