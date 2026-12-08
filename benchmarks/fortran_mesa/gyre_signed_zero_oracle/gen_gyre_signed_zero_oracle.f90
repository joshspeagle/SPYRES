! Program : gen_gyre_signed_zero_oracle
! Purpose : exact IEEE-754 reference rows for the signed-zero behaviour of
!           the unary minus regroupings in GYRE 26.4.1, reached through the
!           public interface of the pristine GYRE build:
!             * eigen_decompose (2x2 closed form, linalg_m.fypp:371,374:
!               q = -0.5_RD*(b + SIGN(1,b)*s)), real and complex matrices;
!             * magnus_diff_rt/_ct%build with MAGNUS_GL2 on a constant
!               equations type (magnus_diff_m.fypp:199:
!               exp(-lambda(i)*this%dx)), which exposes E_l, E_r and scl.
!           Used by the SPYRES port (#1301).
!
! Usage: gen_gyre_signed_zero_oracle <out.tsv>
!
! Output records (tab separated): section id inputs outputs, reals as
! 16-digit hex bit patterns, integers in decimal.

module gen_sz_m

   use ISO_FORTRAN_ENV, only: INT64
   use forum_m, only: RD
   use point_m
   use state_m
   use eqns_m
   use magnus_diff_m
   use ext_real_m
   use ext_complex_m
   use linalg_m

   implicit none

   integer :: u

   ! Constant equations: A(i, st) = A0, independent of the point and state
   type, extends(eqns_rt) :: const_eqns_rt
      real(RD) :: a0(2,2)
   contains
      procedure :: stencil => stencil_rt_
      procedure :: A => A_rt_
      procedure :: xA => xA_rt_
   end type const_eqns_rt

   type, extends(eqns_ct) :: const_eqns_ct
      complex(RD) :: a0(2,2)
   contains
      procedure :: stencil => stencil_ct_
      procedure :: A => A_ct_
      procedure :: xA => xA_ct_
   end type const_eqns_ct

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

   subroutine stencil_rt_(this, pt)
      class(const_eqns_rt), intent(inout) :: this
      type(point_t), intent(in)           :: pt(:)
      this%n_e = 2
   end subroutine stencil_rt_

   function A_rt_(this, i, st) result(A)
      class(const_eqns_rt), intent(in) :: this
      integer, intent(in)              :: i
      class(state_rt), intent(in)      :: st
      real(RD)                         :: A(this%n_e,this%n_e)
      A = this%a0
   end function A_rt_

   function xA_rt_(this, i, st) result(xA)
      class(const_eqns_rt), intent(in) :: this
      integer, intent(in)              :: i
      class(state_rt), intent(in)      :: st
      real(RD)                         :: xA(this%n_e,this%n_e)
      xA = this%a0
   end function xA_rt_

   subroutine stencil_ct_(this, pt)
      class(const_eqns_ct), intent(inout) :: this
      type(point_t), intent(in)           :: pt(:)
      this%n_e = 2
   end subroutine stencil_ct_

   function A_ct_(this, i, st) result(A)
      class(const_eqns_ct), intent(in) :: this
      integer, intent(in)              :: i
      class(state_ct), intent(in)      :: st
      complex(RD)                      :: A(this%n_e,this%n_e)
      A = this%a0
   end function A_ct_

   function xA_ct_(this, i, st) result(xA)
      class(const_eqns_ct), intent(in) :: this
      integer, intent(in)              :: i
      class(state_ct), intent(in)      :: st
      complex(RD)                      :: xA(this%n_e,this%n_e)
      xA = this%a0
   end function xA_ct_

   ! Entry pool: +-0 and values that make the discriminant positive, zero
   ! and negative and give zero-valued components of b, c and s.
   function pool(i) result(x)
      integer, intent(in) :: i
      real(RD)            :: x
      select case (i)
      case (1)
         x = 0._RD
      case (2)
         x = mkreal(INT(Z'8000000000000000', INT64))
      case (3)
         x = 1._RD
      case (4)
         x = -1._RD
      case (5)
         x = 2._RD
      case (6)
         x = -0.5_RD
      case default
         x = 3._RD
      end select
   end function pool

   ! eigen_decompose, 2x2: all 7**4 real matrices and 7**8 would be too many
   ! for complex matrices, so complex rows use real parts and imaginary parts
   ! from a 4-entry pool over a fixed pattern.
   subroutine eig2_real()
      integer     :: i1, i2, i3, i4, id
      real(RD)    :: a(2,2), a_in(2,2)
      complex(RD) :: lam(2), vl(2,2), vr(2,2)
      id = 0
      do i1 = 1, 7
         do i2 = 1, 7
            do i3 = 1, 7
               do i4 = 1, 7
                  a = RESHAPE([pool(i1), pool(i2), pool(i3), pool(i4)], [2,2])
                  a_in = a
                  call eigen_decompose(a, lam, vl, vr)
                  id = id + 1
                  write(u, '(A,A,I0,A)', ADVANCE='NO') 'EIG2_R', CHAR(9), id, CHAR(9)
                  call emit_r(RESHAPE(a_in, [4]))
                  call tab()
                  call emit_c(lam)
                  call emit_c(RESHAPE(vl, [4]))
                  call emit_c(RESHAPE(vr, [4]))
                  write(u, '(A)') ''
               end do
            end do
         end do
      end do
   end subroutine eig2_real

   subroutine eig2_cplx()
      integer     :: k(8), id, n
      complex(RD) :: a(2,2), a_in(2,2)
      complex(RD) :: lam(2), vl(2,2), vr(2,2)
      id = 0
      do n = 0, 4**8 - 1
         k(1) = MODULO(n, 4) + 1
         k(2) = MODULO(n/4, 4) + 1
         k(3) = MODULO(n/16, 4) + 1
         k(4) = MODULO(n/64, 4) + 1
         k(5) = MODULO(n/256, 4) + 1
         k(6) = MODULO(n/1024, 4) + 1
         k(7) = MODULO(n/4096, 4) + 1
         k(8) = MODULO(n/16384, 4) + 1
         ! 4-entry pool: +0, -0, 1, -1 (indices 1,2,3,4 of pool)
         if (MODULO(n, 7) /= 0) cycle  ! thin the 65536 patterns
         a = RESHAPE([CMPLX(pool(k(1)), pool(k(2)), RD), CMPLX(pool(k(3)), pool(k(4)), RD), &
                      CMPLX(pool(k(5)), pool(k(6)), RD), CMPLX(pool(k(7)), pool(k(8)), RD)], [2,2])
         a_in = a
         call eigen_decompose(a, lam, vl, vr)
         id = id + 1
         write(u, '(A,A,I0,A)', ADVANCE='NO') 'EIG2_C', CHAR(9), id, CHAR(9)
         call emit_c(RESHAPE(a_in, [4]))
         call tab()
         call emit_c(lam)
         call emit_c(RESHAPE(vl, [4]))
         call emit_c(RESHAPE(vr, [4]))
         write(u, '(A)') ''
      end do
   end subroutine eig2_cplx

   ! magnus_diff_rt/_ct with MAGNUS_GL2: dOmega = A, so the build receives
   ! the constant matrix; dx = pt_b%x - pt_a%x = 1.
   subroutine magnus_real()
      integer              :: i1, i2, i3, i4, id, idx
      real(RD)             :: dxs(3)
      type(const_eqns_rt)  :: eq
      type(magnus_diff_rt) :: df
      type(state_rt)       :: st
      real(RD)             :: el(2,2), er(2,2)
      type(ext_rt)         :: scl
      type(point_t)        :: pa, pb
      dxs = [1._RD, 0.5_RD, 2._RD]
      st = state_rt(0._RD)
      id = 0
      do idx = 1, 3
      pa = point_t(1, 0._RD)
      pb = point_t(1, dxs(idx))
      do i1 = 1, 7
         do i2 = 1, 7
            do i3 = 1, 7
               do i4 = 1, 7
                  eq%n_e = 2
                  eq%a0 = RESHAPE([pool(i1), pool(i2), pool(i3), pool(i4)], [2,2])
                  df = magnus_diff_rt(eq, pa, pb, 'GL2')
                  call df%build(st, el, er, scl)
                  id = id + 1
                  write(u, '(A,A,I0,A)', ADVANCE='NO') 'MAGNUS_R', CHAR(9), id, CHAR(9)
                  call emit_r([dxs(idx)])
                  call emit_r(RESHAPE(eq%a0, [4]))
                  call tab()
                  call emit_r(RESHAPE(el, [4]))
                  call emit_r(RESHAPE(er, [4]))
                  call emit_r([fraction(scl)])
                  write(u, '(I0)') exponent(scl)
               end do
            end do
         end do
      end do
      end do
   end subroutine magnus_real

   subroutine magnus_cplx()
      integer              :: n, id
      type(const_eqns_ct)  :: eq
      type(magnus_diff_ct) :: df
      type(state_ct)       :: st
      complex(RD)          :: el(2,2), er(2,2)
      type(ext_ct)         :: scl
      type(point_t)        :: pa, pb
      integer              :: k(8), idx
      real(RD)             :: dxs(3)
      dxs = [1._RD, 0.5_RD, 2._RD]
      st = state_ct(CMPLX(0._RD, 0._RD, RD), 0._RD)
      id = 0
      do idx = 1, 3
      pa = point_t(1, 0._RD)
      pb = point_t(1, dxs(idx))
      do n = 0, 4**8 - 1
         if (MODULO(n, 7*idx**2) /= 0) cycle
         k(1) = MODULO(n, 4) + 1
         k(2) = MODULO(n/4, 4) + 1
         k(3) = MODULO(n/16, 4) + 1
         k(4) = MODULO(n/64, 4) + 1
         k(5) = MODULO(n/256, 4) + 1
         k(6) = MODULO(n/1024, 4) + 1
         k(7) = MODULO(n/4096, 4) + 1
         k(8) = MODULO(n/16384, 4) + 1
         eq%n_e = 2
         eq%a0 = RESHAPE([CMPLX(pool(k(1)), pool(k(2)), RD), CMPLX(pool(k(3)), pool(k(4)), RD), &
                          CMPLX(pool(k(5)), pool(k(6)), RD), CMPLX(pool(k(7)), pool(k(8)), RD)], [2,2])
         df = magnus_diff_ct(eq, pa, pb, 'GL2')
         call df%build(st, el, er, scl)
         id = id + 1
         write(u, '(A,A,I0,A)', ADVANCE='NO') 'MAGNUS_C', CHAR(9), id, CHAR(9)
         call emit_r([dxs(idx)])
         call emit_c(RESHAPE(eq%a0, [4]))
         call tab()
         call emit_c(RESHAPE(el, [4]))
         call emit_c(RESHAPE(er, [4]))
         call emit_c([fraction(scl)])
         write(u, '(I0)') exponent(scl)
      end do
      end do
   end subroutine magnus_cplx

   ! exp(ext_rt) (ext_real_m.fypp:622-642, FLOOR(g) at :633) for NaN, infinite,
   ! huge and in-range arguments, and plus/minus/times/divide of ext_rt
   ! operands whose exponents overflow the default integer
   ! (ext_real_m.fypp:304,337 and neighbours).
   subroutine ext_cases()
      real(RD)     :: xs(12)
      integer      :: des(7)
      integer      :: i, j, k, l, id, op
      type(ext_rt) :: a, b, r
      xs = [mkreal(INT(Z'7FF8000000000000', INT64)), mkreal(INT(Z'7FF0000000000000', INT64)), &
            mkreal(INT(Z'FFF0000000000000', INT64)), 1.e300_RD, -1.e300_RD, 3.e9_RD, &
            -3.e9_RD, 1.5_RD, -2.5_RD, 0._RD, 2147483648._RD, -2147483649._RD]
      id = 0
      do i = 1, SIZE(xs)
         a = ext_rt(xs(i))
         r = exp(a)
         id = id + 1
         write(u, '(A,A,I0,A,A,A,A,A,I0,A)', ADVANCE='NO') 'EXT_EXP', CHAR(9), id, CHAR(9), &
            hx(fraction(a)), ' ', '', '', exponent(a), CHAR(9)
         write(u, '(A,A,I0)') hx(fraction(r)), ' ', exponent(r)
      end do
      des = [0, 1, -1, 1073741823, -1073741823, 2147483647 - 2, -2147483647]
      id = 0
      do op = 1, 4
         do i = 1, SIZE(des)
            do j = 1, SIZE(des)
               do k = 1, 2
                  do l = 1, 2
                     a = scale(ext_rt((-1._RD)**k*1.5_RD), des(i))
                     b = scale(ext_rt((-1._RD)**l*0.75_RD), des(j))
                     select case (op)
                     case (1)
                        r = a + b
                     case (2)
                        r = a - b
                     case (3)
                        r = a*b
                     case default
                        r = a/b
                     end select
                     id = id + 1
                     write(u, '(A,A,I0,A,I0,A,A,A,I0,A,A,A,I0,A)', ADVANCE='NO') 'EXT_ARITH', CHAR(9), id, ' ', op, CHAR(9), &
                        hx(fraction(a)), ' ', exponent(a), ' ', hx(fraction(b)), ' ', exponent(b), CHAR(9)
                     write(u, '(A,A,I0)') hx(fraction(r)), ' ', exponent(r)
                  end do
               end do
            end do
         end do
      end do

   end subroutine ext_cases

   ! ext_ct arithmetic with exponents that overflow the default integer
   ! (ext_complex_m.fypp op_plus_cx_cx_ and neighbours, scale_, product_).
   subroutine ext_ccases()
      integer      :: des(7), i, j, k, l, id, op
      type(ext_ct) :: a, b, r
      des = [0, 1, -1, 1073741823, -1073741823, 2147483647 - 2, -2147483647]
      id = 0
      do op = 1, 4
         do i = 1, SIZE(des)
            do j = 1, SIZE(des)
               do k = 1, 2
                  do l = 1, 2
                     a = scale(ext_ct(CMPLX((-1._RD)**k*1.5_RD, 0.25_RD, RD)), des(i))
                     b = scale(ext_ct(CMPLX(0.75_RD, (-1._RD)**l*0.5_RD, RD)), des(j))
                     select case (op)
                     case (1)
                        r = a + b
                     case (2)
                        r = a - b
                     case (3)
                        r = a*b
                     case default
                        r = a/b
                     end select
                     id = id + 1
                     write(u, '(A,A,I0,A,I0,A)', ADVANCE='NO') 'EXT_CARITH', CHAR(9), id, ' ', op, CHAR(9)
                     call emit_c([fraction(a)])
                     write(u, '(I0,A)', ADVANCE='NO') exponent(a), ' '
                     call emit_c([fraction(b)])
                     write(u, '(I0,A)', ADVANCE='NO') exponent(b), CHAR(9)
                     call emit_c([fraction(r)])
                     write(u, '(I0)') exponent(r)
                  end do
               end do
            end do
         end do
      end do
   end subroutine ext_ccases

end module gen_sz_m

program gen_gyre_signed_zero_oracle

   use gen_sz_m
   use math_m, only: init_math

   implicit none

   character(256) :: fname

   call GET_COMMAND_ARGUMENT(1, fname)
   call init_math()
   open(newunit=u, file=TRIM(fname), status='replace', action='write')

   call eig2_real()
   call eig2_cplx()
   call magnus_real()
   call magnus_cplx()
   call ext_cases()
   call ext_ccases()

   close(u)

end program gen_gyre_signed_zero_oracle
