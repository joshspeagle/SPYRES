! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE ext_real_m / ext_complex_m oracle driver.
!
! Links MESA 26.4.1's built libgyre.a and evaluates the extended-range
! constructors, conversions and arithmetic operators of ext_rt and ext_ct
! on finite, signed-zero, subnormal, huge, infinite and NaN inputs. Every
! row records the operands as (fraction, exponent) pairs read back through
! the public FRACTION/EXPONENT generics, so the replay can rebuild the
! exact operand state, and the result as exact IEEE-754 binary64 hex.
!
! The driver is compiled without -ffpe-trap so that overflowing and
! invalid rows run to completion; trapping changes no value that a row
! records.

module gyre_ext_oracle_mod

   use ext_real_m
   use ext_complex_m
   use ISO_FORTRAN_ENV, only: RD => REAL64, INT64

   implicit none

   integer :: iout = 20

   integer, parameter :: NR = 18
   integer, parameter :: NC = 20

   real(RD)    :: rv(NR)
   complex(RD) :: cv(NC)

contains

   function h(x) result(s)
      real(RD), intent(in) :: x
      character(16)        :: s
      write (s, '(Z16.16)') transfer(x, 0_INT64)
   end function h

   function hx(rx) result(s)
      type(ext_rt), intent(in) :: rx
      character(40)            :: s
      write (s, '(A,1X,I0)') h(fraction(rx)), exponent(rx)
   end function hx

   function hc(cx) result(s)
      type(ext_ct), intent(in) :: cx
      character(60)            :: s
      complex(RD)              :: f
      f = fraction(cx)
      write (s, '(A,1X,A,1X,I0)') h(REAL(f)), h(AIMAG(f)), exponent(cx)
   end function hc

   function hz(c) result(s)
      complex(RD), intent(in) :: c
      character(33)           :: s
      s = h(REAL(c))//' '//h(AIMAG(c))
   end function hz

   subroutine init_values()
      real(RD) :: zero, pinf, qnan
      zero = 0._RD
      pinf = transfer(INT(Z'7FF0000000000000', INT64), 0._RD)
      qnan = transfer(INT(Z'7FF8000000000000', INT64), 0._RD)
      rv = [0._RD, -zero, 1._RD, -1._RD, 0.75_RD, -0.6_RD, 3._RD, &
            1.E300_RD, -1.E-300_RD, &
            transfer(INT(Z'0000000000000001', INT64), 0._RD), &
            transfer(INT(Z'800FFFFFFFFFFFFF', INT64), 0._RD), &
            HUGE(0._RD), -pinf, pinf, qnan, -qnan, 0.1_RD, 2.5E-310_RD]
      cv = [CMPLX(0._RD, 0._RD, RD), CMPLX(-zero, 0._RD, RD), &
            CMPLX(0._RD, -zero, RD), CMPLX(-zero, -zero, RD), &
            CMPLX(1._RD, 0._RD, RD), CMPLX(0._RD, 1._RD, RD), &
            CMPLX(-3._RD, 4.E-300_RD, RD), CMPLX(1.E-310_RD, 2._RD, RD), &
            CMPLX(pinf, 0._RD, RD), CMPLX(0._RD, qnan, RD), &
            CMPLX(qnan, 1._RD, RD), CMPLX(1.E300_RD, -1.E300_RD, RD), &
            CMPLX(0.5_RD, -0.25_RD, RD), CMPLX(-1.E-320_RD, 0._RD, RD), &
            CMPLX(-zero, 7._RD, RD), CMPLX(1.E-300_RD, -1.E300_RD, RD), &
            CMPLX(-pinf, pinf, RD), CMPLX(0.1_RD, 0.3_RD, RD), &
            CMPLX(-2._RD, -zero, RD), CMPLX(1.E-5_RD, 1.E-5_RD, RD)]
   end subroutine init_values

   ! ext_rt operands: each real split, then shifted by a few exponents

   subroutine real_operands(xs, n)
      type(ext_rt), intent(out) :: xs(:)
      integer, intent(out)      :: n
      integer, parameter        :: shifts(4) = [0, 2000, -3000, 2147483000]
      integer                   :: i, k
      n = 0
      do i = 1, NR
         do k = 1, SIZE(shifts)
            if (k > 1 .AND. (i == 13 .OR. i == 14 .OR. i == 15 .OR. i == 16)) cycle
            n = n + 1
            xs(n) = scale(ext_rt(rv(i)), shifts(k))
         end do
      end do
   end subroutine real_operands

   subroutine run_real()
      type(ext_rt) :: xs(80), a, b
      integer      :: n, i, j
      real(RD)     :: r

      ! Constructors and split_ (ext_rt_r_, ext_rt_c_)
      do i = 1, NR
         write (iout, '(A,1X,A,1X,A)') 'RR', h(rv(i)), trim(hx(ext_rt(rv(i))))
      end do
      do i = 1, NC
         write (iout, '(A,1X,A,1X,A)') 'RC', hz(cv(i)), trim(hx(ext_rt(cv(i))))
      end do

      call real_operands(xs, n)

      ! Unary routines: real_, abs_, exp_ (moderate magnitudes), sqrt_,
      ! valid_, unary minus
      do i = 1, n
         a = xs(i)
         r = real(a)
         write (iout, '(A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,L1)') 'RU', trim(hx(a)), &
            h(r), trim(hx(abs(a))), trim(hx(sqrt(a))), trim(hx(-a)), valid(a)
         if (exponent(a) < 12 .AND. exponent(a) > -1100) then
            write (iout, '(A,1X,A,1X,A)') 'RE', trim(hx(a)), trim(hx(exp(a)))
         end if
      end do

      ! Binary operators
      do i = 1, n
         do j = 1, n
            a = xs(i)
            b = xs(j)
            write (iout, '(A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,6L1)') 'RB', &
               trim(hx(a)), trim(hx(b)), trim(hx(a + b)), trim(hx(a - b)), &
               trim(hx(a*b)), trim(hx(a/b)), &
               a == b, a /= b, a < b, a > b, a <= b, a >= b
            write (iout, '(A,1X,A,1X,A,1X,A,1X,A)') 'RM', trim(hx(a)), trim(hx(b)), &
               trim(hx(max(a, b))), trim(hx(min(a, b)))
         end do
      end do

      ! product_ over leading slices
      do i = 1, n, 3
         write (iout, '(A,1X,I0,1X,I0,1X,A)') 'RP', 1, i, trim(hx(product(xs(1:i))))
         write (iout, '(A,1X,I0,1X,I0,1X,A)') 'RP', i, n, trim(hx(product(xs(i:n))))
      end do
   end subroutine run_real

   subroutine run_complex()
      type(ext_ct) :: xs(80), a, b
      type(ext_rt) :: rxs(80)
      integer      :: n, nr_, i, j
      integer, parameter :: shifts(3) = [0, 2000, -2500]
      complex(RD)  :: c

      ! Constructors (ext_ct_c_, ext_ct_r_, ext_ct_r_i_)
      do i = 1, NC
         write (iout, '(A,1X,A,1X,A)') 'CC', hz(cv(i)), trim(hc(ext_ct(cv(i))))
      end do
      do i = 1, NR
         write (iout, '(A,1X,A,1X,A)') 'CR', h(rv(i)), trim(hc(ext_ct(rv(i))))
         do j = 1, NR, 2
            write (iout, '(A,1X,A,1X,A,1X,A)') 'CI', h(rv(i)), h(rv(j)), &
               trim(hc(ext_ct(rv(i), rv(j))))
         end do
      end do

      ! ext_ct_rx_, ext_ct_rx_ix_
      call real_operands(rxs, nr_)
      do i = 1, nr_
         write (iout, '(A,1X,A,1X,A)') 'CX', trim(hx(rxs(i))), trim(hc(ext_ct(rxs(i))))
         do j = 1, nr_, 5
            write (iout, '(A,1X,A,1X,A,1X,A)') 'CY', trim(hx(rxs(i))), trim(hx(rxs(j))), &
               trim(hc(ext_ct(rxs(i), rxs(j))))
         end do
      end do

      n = 0
      do i = 1, NC
         do j = 1, SIZE(shifts)
            if (j > 1 .AND. (i == 9 .OR. i == 10 .OR. i == 11 .OR. i == 17)) cycle
            n = n + 1
            xs(n) = scale(ext_ct(cv(i)), shifts(j))
         end do
      end do

      ! Unary: cmplx_, real_, real_part_, imag_part_, ext_rt_cx_, abs_,
      ! sqrt_, conjg_, valid_, unary minus, exp_ (moderate magnitudes)
      do i = 1, n
         a = xs(i)
         c = cmplx(a)
         write (iout, '(A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,L1)') 'CU', &
            trim(hc(a)), hz(c), h(real(a)), trim(hx(real_part(a))), &
            trim(hx(imag_part(a))), trim(hx(ext_rt(a))), trim(hx(abs(a))), &
            trim(hc(sqrt(a))), trim(hc(conjg(a))), trim(hc(-a)), valid(a)
         if (exponent(a) < 8 .AND. exponent(a) > -1100) then
            write (iout, '(A,1X,A,1X,A)') 'CE', trim(hc(a)), trim(hc(exp(a)))
         end if
      end do

      ! Binary operators
      do i = 1, n
         do j = 1, n
            a = xs(i)
            b = xs(j)
            write (iout, '(A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,A,1X,2L1)') 'CB', &
               trim(hc(a)), trim(hc(b)), trim(hc(a + b)), trim(hc(a - b)), &
               trim(hc(a*b)), trim(hc(a/b)), a == b, a /= b
         end do
      end do

      ! product_ over leading slices
      do i = 1, n, 3
         write (iout, '(A,1X,I0,1X,I0,1X,A)') 'CP', 1, i, trim(hc(product(xs(1:i))))
         write (iout, '(A,1X,I0,1X,I0,1X,A)') 'CP', i, n, trim(hc(product(xs(i:n))))
      end do
   end subroutine run_complex

end module gyre_ext_oracle_mod

program gen_gyre_ext_oracle
   use gyre_ext_oracle_mod
   use ISO_FORTRAN_ENV, only: compiler_version
   implicit none

   character(len=256) :: out_path, ver_path, ver_str, sdk_str
   integer :: nargs, iver, ios

   nargs = command_argument_count()
   if (nargs < 2) then
      write (*, '(A)') 'usage: gen_gyre_ext_oracle <out.hex> <MESA_DIR/data/version_number>'
      stop 1
   end if
   call get_command_argument(1, out_path)
   call get_command_argument(2, ver_path)
   open (newunit=iver, file=trim(ver_path), status='old', action='read', iostat=ios)
   if (ios /= 0) stop 'cannot read version_number'
   read (iver, '(A)') ver_str
   close (iver)
   call get_environment_variable('MESASDK_VERSION', sdk_str)

   call init_values()

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A)') '# MESA version: ', trim(ver_str)
   write (iout, '(A,A)') '# compiler: ', compiler_version()
   write (iout, '(A,A)') '# MESA SDK: ', trim(sdk_str)
   write (iout, '(A)') '# GYRE ext_real_m / ext_complex_m oracle (linked libgyre.a); see README.md for row kinds'

   call run_real()
   call run_complex()

   close (iout)
   write (*, '(A,A)') 'wrote ', trim(out_path)
end program gen_gyre_ext_oracle
