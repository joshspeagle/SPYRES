! Program : gen_gyre_minmax_oracle
! Purpose : exact IEEE-754 reference rows for the Fortran MAX/MIN operand
!           order and NaN, signed-zero and infinity behaviour of GYRE routines
!           reachable through the public interface of the MESA 26.4.1 GYRE
!           build: grid_t(gr_base, x_i, x_o), ext_rt max/min, and
!           deriv(..., 'MONO'). Used by the SPYRES port (#1301).
!
! Usage: gen_gyre_minmax_oracle <out.tsv>
!
! Output records (tab separated): section id inputs outputs, reals as
! 16-digit hex bit patterns, integers in decimal.

module gen_minmax_m

   use ISO_FORTRAN_ENV, only: INT64, REAL64
   use grid_m
   use ext_real_m
   use deriv_m

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer            :: u

contains

   function hx(x) result(s)
      real(RD), intent(in) :: x
      character(16)        :: s
      write(s, '(Z16.16)') TRANSFER(x, 0_INT64)
   end function hx

   function mkreal(bits) result(x)
      integer(INT64), intent(in) :: bits
      real(RD)                   :: x
      x = TRANSFER(bits, 0._RD)
   end function mkreal

end module gen_minmax_m

program gen_gyre_minmax_oracle

   use gen_minmax_m

   implicit none

   character(256)             :: fname
   real(RD)                   :: xs(10)
   real(RD)                   :: ev(8)
   real(RD)                   :: base_x(3)
   type(grid_t)               :: gr_base
   type(grid_t)               :: gr
   type(ext_rt)               :: ra
   type(ext_rt)               :: rb
   type(ext_rt)               :: rm
   real(RD)                   :: df(5)
   real(RD)                   :: xx(5)
   real(RD)                   :: ff(5)
   integer                    :: i
   integer                    :: j
   integer                    :: k
   integer                    :: id

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   ! Values: NaN, -0, +0, +Inf, -Inf, and finite values on both sides
   xs(1) = mkreal(INT(Z'7FF8000000000000', INT64))
   xs(2) = mkreal(INT(Z'8000000000000000', INT64))
   xs(3) = 0._RD
   xs(4) = mkreal(INT(Z'7FF0000000000000', INT64))
   xs(5) = mkreal(INT(Z'FFF0000000000000', INT64))
   xs(6) = -0.5_RD
   xs(7) = 0.25_RD
   xs(8) = 0.75_RD
   xs(9) = 1._RD
   xs(10) = 2._RD

   ! grid_t(gr_base, x_i, x_o) (grid_m.fypp:125-165): MAX(x_i, base x_i),
   ! MIN(x_o, base x_o)
   base_x = [0._RD, 0.5_RD, 1._RD]
   gr_base = grid_t(base_x)

   id = 0
   do i = 1, SIZE(xs)
      do j = 1, SIZE(xs)
         gr = grid_t(gr_base, xs(i), xs(j))
         id = id + 1
         write(u, '(A,A,I0,A,A,A,A,A,I0,A,A,A,I0,A,A,A,I0)') 'GRID_NEST', CHAR(9), id, CHAR(9), &
            hx(xs(i)), ' ', hx(xs(j)), CHAR(9), gr%n, CHAR(9), hx(gr%pt(1)%x), ' ', gr%pt(1)%s, ' ', &
            hx(gr%pt(gr%n)%x), ' ', gr%pt(gr%n)%s
      end do
   end do

   ! ext_rt max and min (ext_real_m.fypp:701-760): values with equal and
   ! different exponents and signs, including +0 and -0
   ev = [0._RD, mkreal(INT(Z'8000000000000000', INT64)), 1._RD, -1._RD, 1.5_RD, -1.5_RD, 4._RD, -4._RD]
   id = 0
   do i = 1, SIZE(ev)
      do j = 1, SIZE(ev)
         ra = ext_rt(ev(i))
         rb = ext_rt(ev(j))
         id = id + 1
         rm = max(ra, rb)
         write(u, '(A,A,I0,A,A,A,A,A,A,A,I0)') 'EXT_MAX', CHAR(9), id, CHAR(9), hx(ev(i)), ' ', hx(ev(j)), &
            CHAR(9), hx(fraction(rm)), ' ', exponent(rm)
         rm = min(ra, rb)
         write(u, '(A,A,I0,A,A,A,A,A,A,A,I0)') 'EXT_MIN', CHAR(9), id, CHAR(9), hx(ev(i)), ' ', hx(ev(j)), &
            CHAR(9), hx(fraction(rm)), ' ', exponent(rm)
      end do
   end do

   ! deriv(x, f, 'MONO') (deriv_m.fypp:212-270): MIN(abs(s(i-1)), abs(s(i)),
   ! 0.5*abs(p(i))) with zero, signed-zero and NaN data
   xx = [0._RD, 1._RD, 2._RD, 3._RD, 4._RD]
   id = 0
   do k = 1, 2
      do i = 1, SIZE(xs)
         do j = 1, SIZE(xs)
            ff = [0._RD, xs(i), xs(j), 1._RD, 0.5_RD]
            if (k == 2) ff = [xs(i), 1._RD, xs(j), 0.5_RD, mkreal(INT(Z'8000000000000000', INT64))]
            df = deriv(xx, ff, 'MONO')
            id = id + 1
            write(u, '(A,A,I0,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A)') 'DERIV_MONO', CHAR(9), id, CHAR(9), &
               hx(ff(1)), ' ', hx(ff(2)), ' ', hx(ff(3)), ' ', hx(ff(4)), ' ', hx(ff(5)), CHAR(9), &
               hx(df(1)), ' ', hx(df(2)), ' ', hx(df(3)), ' ', hx(df(4)), ' ', hx(df(5))
         end do
      end do
   end do

   close(u)

end program gen_gyre_minmax_oracle
