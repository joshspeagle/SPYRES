! Program : gen_gyre_minmax_oracle
! Purpose : exact IEEE-754 reference rows for the Fortran MAX/MIN operand
!           order and NaN, signed-zero and infinity behaviour of GYRE routines
!           reachable through the public interface of the MESA 26.4.1 GYRE
!           build: grid_t(gr_base, x_i, x_o), ext_rt max/min, and
!           deriv(..., 'MONO'). Used by the SPYRES port (#1301).
!
! Usage: gen_gyre_minmax_oracle <out.tsv> <scratch.h5>
!
! Output records (tab separated): section id inputs outputs, reals as
! 16-digit hex bit patterns, integers in decimal.

module gen_minmax_m

   use ISO_FORTRAN_ENV, only: INT64, REAL64
   use grid_m
   use ext_real_m
   use deriv_m
   use block_sysmtx_m
   use ext_complex_m, only: ext_ct
   use hdf5io_m
   use root_m
   use status_m

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer            :: u
   character(256)     :: h5file
   complex(RD)        :: seq(8)
   integer            :: nseq = 0
   integer            :: ncall = 0
   integer(INT64)     :: rs = 1234567890123_INT64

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

   function val(k) result(x)
      integer, intent(in) :: k
      real(RD)            :: x
      x = (0.5_RD + MODULO(7*k, 13)*0.375_RD)*(-1._RD)**k
   end function val

   function special(i) result(x)
      integer, intent(in) :: i
      real(RD)            :: x
      select case (i)
      case (1)
         x = mkreal(INT(Z'7FF8000000000000', INT64))
      case (2)
         x = mkreal(INT(Z'7FF0000000000000', INT64))
      case (3)
         x = mkreal(INT(Z'FFF0000000000000', INT64))
      case (4)
         x = mkreal(INT(Z'8000000000000000', INT64))
      case (5)
         x = 0._RD
      case default
         x = 7._RD
      end select
   end function special

   subroutine emit_r(x)
      real(RD), intent(in) :: x(:)
      integer              :: i
      do i = 1, SIZE(x)
         write(u, '(A,A)', ADVANCE='NO') hx(x(i)), ' '
      end do
   end subroutine emit_r

   subroutine emit_c(z)
      complex(RD), intent(in) :: z(:)
      integer                 :: i
      do i = 1, SIZE(z)
         write(u, '(A,A,A,A)', ADVANCE='NO') hx(REAL(z(i))), ' ', hx(AIMAG(z(i))), ' '
      end do
   end subroutine emit_c

   subroutine tab()
      write(u, '(A)', ADVANCE='NO') CHAR(9)
   end subroutine tab

   ! block_sysmtx_rt rows (block_sysmtx_m.fypp:314-351, scale_rows_): with n = 1
   ! the factorization loop does not run, so the dump after factor() holds the
   ! scaled rows and scales. Special values sit first and later in rows, in E_l
   ! and E_r at the same and at different positions.
   subroutine scale_real()
      integer              :: ia, ib, p1, p2, id, k
      real(RD)             :: bi(1,3), bo(2,3), el(3,3), er(3,3), si(1), so(2)
      real(RD)             :: obi(1,3), obo(2,3), oel(3,3,1), oer(3,3,1), osi(1), oso(2), osf(1)
      integer              :: ose(1)
      type(block_sysmtx_rt) :: sm
      type(hdf5io_t)       :: hi

      id = 0
      do ia = 1, 6
         do p1 = 1, 3
            do ib = 1, 6
               do p2 = 1, 3
                  bi = RESHAPE([(val(k), k=1,3)], [1,3])
                  bo = RESHAPE([(val(k), k=4,9)], [2,3])
                  el = RESHAPE([(val(k), k=10,18)], [3,3])
                  er = RESHAPE([(val(k), k=19,27)], [3,3])
                  si = [1.5_RD]
                  so = [0.75_RD, 2._RD]
                  bi(1,p1) = special(ia)
                  bo(1,p2) = special(ib)
                  bo(2,p1) = special(ib)
                  el(1,p1) = special(ia)
                  er(1,p2) = special(ib)
                  el(2,p2) = special(ib)
                  er(2,p1) = special(ia)
                  el(3,p1) = special(ia)
                  er(3,p1) = special(ib)

                  sm = block_sysmtx_rt(1, 3, 1, 2)
                  call sm%set_B_i(bi, si)
                  call sm%set_B_o(bo, so)
                  call sm%set_E(1, el, er, ext_rt(1._RD))
                  call sm%factor()

                  hi = hdf5io_t(TRIM(h5file), CREATE_FILE)
                  call sm%dump(hi)
                  call hi%final()
                  hi = hdf5io_t(TRIM(h5file), OPEN_FILE_RO)
                  call hi%read_dset('B_i', obi)
                  call hi%read_dset('B_o', obo)
                  call hi%read_dset('E_l', oel)
                  call hi%read_dset('E_r', oer)
                  call hi%read_dset('scl_i', osi)
                  call hi%read_dset('scl_o', oso)
                  call hi%read_dset('scl_f', osf)
                  call hi%read_dset('scl_e', ose)
                  call hi%final()

                  id = id + 1
                  write(u, '(A,A,I0,A)', ADVANCE='NO') 'SCALE_RT', CHAR(9), id, CHAR(9)
                  call emit_r([bi, bo, el, er, si, so])
                  call tab()
                  call emit_r([obi, obo, oel(:,:,1), oer(:,:,1), osi, oso, osf])
                  write(u, '(I0)') ose(1)
               end do
            end do
         end do
      end do

   end subroutine scale_real

   ! block_sysmtx_ct rows: as above with complex entries; the special value is
   ! placed in the real part (part = 1) or the imaginary part (part = 2).
   subroutine scale_cplx()
      integer              :: part, ia, ib, p1, p2, id, k
      complex(RD)          :: bi(1,3), bo(2,3), el(3,3), er(3,3), si(1), so(2)
      complex(RD)          :: obi(1,3), obo(2,3), oel(3,3,1), oer(3,3,1), osi(1), oso(2), osf(1)
      integer              :: ose(1)
      type(block_sysmtx_ct) :: sm
      type(hdf5io_t)       :: hi

      id = 0
      do part = 1, 2
         do ia = 1, 6
            do p1 = 1, 3
               do ib = 1, 6
                  do p2 = 1, 3
                     bi = RESHAPE([(CMPLX(val(k), val(k+31), RD), k=1,3)], [1,3])
                     bo = RESHAPE([(CMPLX(val(k), val(k+31), RD), k=4,9)], [2,3])
                     el = RESHAPE([(CMPLX(val(k), val(k+31), RD), k=10,18)], [3,3])
                     er = RESHAPE([(CMPLX(val(k), val(k+31), RD), k=19,27)], [3,3])
                     si = [CMPLX(1.5_RD, 0.25_RD, RD)]
                     so = [CMPLX(0.75_RD, -0.5_RD, RD), CMPLX(2._RD, 1._RD, RD)]
                     call put(bi(1,p1), special(ia), part)
                     call put(bo(1,p2), special(ib), part)
                     call put(bo(2,p1), special(ib), part)
                     call put(el(1,p1), special(ia), part)
                     call put(er(1,p2), special(ib), part)
                     call put(el(2,p2), special(ib), part)
                     call put(er(2,p1), special(ia), part)
                     call put(el(3,p1), special(ia), part)
                     call put(er(3,p1), special(ib), part)

                     sm = block_sysmtx_ct(1, 3, 1, 2)
                     call sm%set_B_i(bi, si)
                     call sm%set_B_o(bo, so)
                     call sm%set_E(1, el, er, ext_ct(CMPLX(1._RD, 0._RD, RD)))
                     call sm%factor()

                     hi = hdf5io_t(TRIM(h5file), CREATE_FILE)
                     call sm%dump(hi)
                     call hi%final()
                     hi = hdf5io_t(TRIM(h5file), OPEN_FILE_RO)
                     call hi%read_dset('B_i', obi)
                     call hi%read_dset('B_o', obo)
                     call hi%read_dset('E_l', oel)
                     call hi%read_dset('E_r', oer)
                     call hi%read_dset('scl_i', osi)
                     call hi%read_dset('scl_o', oso)
                     call hi%read_dset('scl_f', osf)
                     call hi%read_dset('scl_e', ose)
                     call hi%final()

                     id = id + 1
                     write(u, '(A,A,I0,A)', ADVANCE='NO') 'SCALE_CT', CHAR(9), id, CHAR(9)
                     call emit_c([bi, bo, el, er, si, so])
                     call tab()
                     call emit_c([obi, obo, oel(:,:,1), oer(:,:,1), osi, oso, osf])
                     write(u, '(I0)') ose(1)
                  end do
               end do
            end do
         end do
      end do

   end subroutine scale_cplx

   subroutine put(z, x, part)
      complex(RD), intent(inout) :: z
      real(RD), intent(in)       :: x
      integer, intent(in)        :: part
      if (part == 1) then
         z = CMPLX(x, AIMAG(z), RD)
      else
         z = CMPLX(REAL(z), x, RD)
      end if
   end subroutine put

   function rnd_u64() result(r)
      integer(INT64) :: r
      rs = IEOR(rs, SHIFTR(rs, 12))
      rs = IEOR(rs, SHIFTL(rs, 25))
      rs = IEOR(rs, SHIFTR(rs, 27))
      r = rs*2685821657736338717_INT64
   end function rnd_u64

   function rnd_u() result(x)
      real(RD) :: x
      x = REAL(SHIFTR(rnd_u64(), 11), RD)*2._RD**(-53)*2._RD - 1._RD
   end function rnd_u

   function rnd_cplx() result(z)
      complex(RD) :: z
      real(RD)    :: re, im
      re = rnd_u()
      im = rnd_u()
      z = CMPLX(re, im, RD)
   end function rnd_cplx

   function rnd_pool_cplx() result(z)
      complex(RD) :: z
      real(RD)    :: re, im
      re = pool(rnd_pick(10))
      im = pool(rnd_pick(10))
      z = CMPLX(re, im, RD)
   end function rnd_pool_cplx

   function rnd_pick(n) result(i)
      integer, intent(in) :: n
      integer             :: i
      i = 1 + INT(MODULO(SHIFTR(rnd_u64(), 11), INT(n, INT64)))
   end function rnd_pick

   function pool(i) result(x)
      integer, intent(in) :: i
      real(RD)            :: x
      select case (i)
      case (1)
         x = mkreal(INT(Z'7FF8000000000000', INT64))
      case (2)
         x = mkreal(INT(Z'7FF0000000000000', INT64))
      case (3)
         x = mkreal(INT(Z'FFF0000000000000', INT64))
      case (4)
         x = mkreal(INT(Z'8000000000000000', INT64))
      case (5)
         x = 0._RD
      case (6)
         x = 1._RD
      case (7)
         x = -2._RD
      case (8)
         x = 1.e-300_RD
      case (9)
         x = 1.e300_RD
      case default
         x = 0.5_RD
      end select
   end function pool

   subroutine eval_seq(z, func, stat)
      complex(RD), intent(in)  :: z
      complex(RD), intent(out) :: func
      integer, intent(out)     :: stat
      ncall = ncall + 1
      if (ncall <= nseq) then
         func = seq(ncall)
         stat = STAT_OK
      else
         func = (0._RD, 0._RD)
         stat = STAT_ITER_MAX
      end if
   end subroutine eval_seq

   ! expand_bracket_c_ (root_m.fypp:923-1026): f values come from a table, so
   ! the NaN, signed-zero and infinity behaviour of MAX(abs(f_a), abs(f_b)) and
   ! of the comparisons is observed through the final bracket and statuses.
   subroutine expand_cases()
      integer     :: k, i, clampcode, rel, tolcode
      complex(RD) :: za, zb, fa, fb, za0, zb0
      real(RD)    :: tol
      integer     :: stat
      logical     :: ca, cb, rt

      do k = 1, 600
         za = rnd_cplx()
         zb = rnd_cplx()
         if (za == zb) zb = zb + (1._RD, 0._RD)
         tolcode = rnd_pick(5)
         select case (tolcode)
         case (1)
            tol = 0._RD
         case (2)
            tol = 1.e-3_RD
         case (3)
            tol = 1.e-12_RD
         case (4)
            tol = pool(1)
         case default
            tol = pool(2)
         end select
         clampcode = rnd_pick(3) - 1
         rel = rnd_pick(2) - 1
         nseq = 2 + rnd_pick(6) - 1
         do i = 1, nseq
            seq(i) = rnd_pool_cplx()
         end do
         ca = clampcode == 1
         cb = clampcode == 2
         rt = rel == 1
         za0 = za
         zb0 = zb
         ncall = 0
         fa = (0._RD, 0._RD)
         fb = (0._RD, 0._RD)
         call expand_bracket(eval_seq, za, zb, tol, stat, clamp_a=ca, clamp_b=cb, relative_tol=rt, f_z_a=fa, f_z_b=fb)

         write(u, '(A,A,I0,A)', ADVANCE='NO') 'EXPAND_C', CHAR(9), k, CHAR(9)
         call emit_c([za0, zb0])
         call emit_r([tol])
         write(u, '(I0,A,I0,A,I0,A,I0,A)', ADVANCE='NO') clampcode, ' ', rel, ' ', nseq, ' ', 0, ' '
         call emit_c(seq(1:nseq))
         call tab()
         write(u, '(I0,A,I0,A)', ADVANCE='NO') stat, ' ', ncall, ' '
         call emit_c([za, zb, fa, fb])
         write(u, '(A)') ''
      end do
   end subroutine expand_cases

   ! expand_bracket_c_ rows that pin the operand order of
   ! max(abs(f_a), abs(f_b)) (root_m.fypp:990-992; root_m.o expand_bracket_c_
   ! +0x447c, maxsd with src abs(f_a)). The two operand orders differ only
   ! when one of abs(f_a), abs(f_b) is NaN (abs is never -0, so there is no
   ! signed-zero tie). The rows put NaN, infinite and signed-zero parts in
   ! f_a and f_b, with relative and absolute tolerances of -1, -Inf and 0:
   ! a NaN abs(f) needs a NaN part, and CRMATH's hypot (abs of a complex in
   ! this build) then returns NaN for abs(f_a - f_b) too, also with an
   ! infinite part, so the break test is false in both orders. The rows
   ! record that the order is not observable here.
   subroutine expand_targeted()
      integer     :: k, ia, ib, it, rel, clampcode
      complex(RD) :: za, zb, fa, fb, za0, zb0, fz(6)
      real(RD)    :: tols(3), tol
      integer     :: stat

      fz(1) = CMPLX(pool(1), 1._RD, RD)
      fz(2) = CMPLX(0._RD, pool(2), RD)
      fz(3) = CMPLX(pool(2), 0._RD, RD)
      fz(4) = CMPLX(1._RD, pool(1), RD)
      fz(5) = CMPLX(pool(4), 0._RD, RD)
      fz(6) = CMPLX(0._RD, pool(4), RD)
      tols = [-1._RD, pool(3), 0._RD]

      k = 0
      do ia = 1, 6
         do ib = 1, 6
            do it = 1, 3
               do rel = 0, 1
                  do clampcode = 0, 2
                     za = CMPLX(0.25_RD, 0.5_RD, RD)
                     zb = CMPLX(1._RD, -0.75_RD, RD)
                     tol = tols(it)
                     nseq = 2
                     seq(1) = fz(ia)
                     seq(2) = fz(ib)
                     za0 = za
                     zb0 = zb
                     ncall = 0
                     fa = (0._RD, 0._RD)
                     fb = (0._RD, 0._RD)
                     call expand_bracket(eval_seq, za, zb, tol, stat, clamp_a=clampcode == 1, &
                        clamp_b=clampcode == 2, relative_tol=rel == 1, f_z_a=fa, f_z_b=fb)
                     k = k + 1
                     write(u, '(A,A,I0,A)', ADVANCE='NO') 'EXPAND_CT', CHAR(9), k, CHAR(9)
                     call emit_c([za0, zb0])
                     call emit_r([tol])
                     write(u, '(I0,A,I0,A,I0,A,I0,A)', ADVANCE='NO') clampcode, ' ', rel, ' ', nseq, ' ', 0, ' '
                     call emit_c(seq(1:nseq))
                     call tab()
                     write(u, '(I0,A,I0,A)', ADVANCE='NO') stat, ' ', ncall, ' '
                     call emit_c([za, zb, fa, fb])
                     write(u, '(A)') ''
                  end do
               end do
            end do
         end do
      end do
   end subroutine expand_targeted

end module gen_minmax_m

program gen_gyre_minmax_oracle

   use gen_minmax_m
   use math_m, only: init_math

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

   call init_math()

   call GET_COMMAND_ARGUMENT(1, fname)
   call GET_COMMAND_ARGUMENT(2, h5file)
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

   ! block_sysmtx scale_rows_ (block_sysmtx_m.fypp:314-351)
   call scale_real()
   call scale_cplx()
   call expand_cases()
   call expand_targeted()

   close(u)

end program gen_gyre_minmax_oracle
