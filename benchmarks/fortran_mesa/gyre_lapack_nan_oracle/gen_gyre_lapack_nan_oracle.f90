! Program : gen_gyre_lapack_nan_oracle
! Purpose : exact IEEE-754 reference rows for DLAPY3, ZLARTG, DZNRM2, ZLASSQ,
!           ZLARFG, ZSCAL, ZROT, ZLAQR1, ZLAQR0, ZBDSQR, DLADIV, ZGEMM, ZGEMV,
!           ZGERC, ZLAHQR, ZLAQR3, ZLAQR5, ZLAQR0G, ZDROT, ZLASR, ZDSCAL,
!           ZDOTC, ZDOTU, ZAXPY, ZTRSV, ZLATRS, ZGEBAK, ZTREVC3, and ZGEEV with
!           NaN, infinite, signed-zero, tiny, huge, and mixed arguments, from
!           the MESA SDK x86_64-linux-26.6.1 crmath-slot liblapack/libblas that
!           MESA 26.4.1 links (#1455, #1976, #1981, #1983, #1984, #1988).
!           Existing sections stay unchanged; new sections pin all routed
!           operand orders (#1980, #1981, #1983, #1984, #1988).
!
! Usage: gen_gyre_lapack_nan_oracle <out.tsv>
!
! Records (tab separated; reals as Z16.16 bit patterns, complex as re im):
!   DLAPY3  id  x y z                | w
!   DLAPY3P id  x y z                | w       (NaNs with different payloads)
!   ZLARTG  id  f g                  | c s r
!   ZLARTGP id  f g                  | c s r   (NaNs with different payloads)
!   DZNRM2  id  x(1..n)              | nrm
!   ZLASSQ  id  scl sumsq x(1..n)    | scl sumsq
!   ZLARFG  id  alpha x1             | xu_a(re im) xu(re im) tau(re im) xg(re im)
!   ZSCAL   id  za x                 | xu(re im) xg(re im)  (unit & incx=2)
!   ZROT    id  c s cx cy            | cx_u cy_u cx_g cy_g  (unit & incx=2)
!   ZLAQR1  id  n h s1 s2            | v(1..n)
!   ZLAQR0  id  defl_hi h00..h11     | info w(1..16)
!   ZBDSQR  id  is_lo d(1..4) e..    | info d(1..4) e(1..3) vt(1..4,1) u(1,1..4)
!   DLADIV  id  a b c d              | p q
!   ZGEMM   id  ta tb m n k a b A(4x4) B(4x4) C(3x2) | C
!   ZGEMV   id  tr m n ix iy a b A x y | y
!   ZGERC   id  m n ix iy a A x y    | A
!   ZLAHQR  id  n wt wz ilo ihi H Z  | info W H Z
!   ZLAQR3  id  wt wz kt kb nw H Z   | ns nd SH H Z
!   ZLAQR5  id  wt wz k22 kt kb ns S H Z | H Z
!   ZLAQR0G id  wt H_hess(151)       | info w(1..16) H(16x16)
!   ZDROT   id  c s cx cy            | cx_u cy_u cx_g cy_g  (unit & incx=2)
!   ZLASR   id  code c1 c2 s1 s2 a.. | a(1..3)              (12 combos)
!   ZDSCAL  id  da x                 | xu xg                (unit & incx=2)
!   ZDOTC   id  x(1..2) y(1..2)      | dot_u dot_g          (unit & incx=2)
!   ZDOTU   id  x(1..2) y(1..2)      | dot_u dot_g          (unit & incx=2)
!   ZAXPY   id  za x(1..2) y(1..2)   | yu(1..2) yg(1..2)    (unit & incx=2)
!   ZTRSV   id  code A(3x3) b(1..3)  | xu(1..3) xg(1..3)    (12 combos, incx=2)
!   ZLATRS  id  code A(3x3) x(1..3)  | scale x(1..3) cnorm(1..3) (12 combos)
!   ZGEBAK  id  side ilo ihi scale(1..3) V(3x3) | V         (JOB = 'B')
!   ZTREVC3 id  side howmny blk T(3x3) Q(3x3) | VL (side /= R) VR (side /= L)
!   ZGEEV   id  n A(n x n)           | info w VL VR, or the ZGEBAL argument number
!   (code = 6*uplo + 2*trans + diag, uplo U/L, trans N/T/C, diag N/U;
!    side 0/1/2 = L/R/B, howmny 0/1 = A/B, blk 0/1 = LWORK 6/51)

module xerbla_1988
   implicit none
   logical :: xerbla_allowed = .false.
   integer :: xerbla_info = 0
end module xerbla_1988

program gen_gyre_lapack_nan_oracle

   use ISO_FORTRAN_ENV, only: INT64
   use xerbla_1988

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer            :: u, i, j, k, l, id
   character(256)     :: fname
   real(RD)           :: pool(10), ppool(5), qpool(7), w, c
   complex(RD)        :: f, g, s, r
   real(RD), external :: dlapy3

   external :: zlartg, zlassq, zlarfg, zscal, zrot, zlaqr1, zlaqr0, zbdsqr, &
               dladiv, zgemm, zgemv, zgerc, zlahqr, zlaqr3, zlaqr5, zdrot, zlasr, &
               zdscal, zaxpy, ztrsv, zlatrs, zgebak, ztrevc3, zgeev, zlascl, zgebal
   real(RD), external :: dznrm2

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   write(u, '(A)') '# SPYRES GYRE LAPACK/BLAS NaN and special-value rows (#1455, #1976, #1981, #1983, #1984, #1988)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesa_zenodo_record: 19722306'
   write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
   write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
   write(u, '(A)') '# libraries: SDK crmath math slot liblapack and libblas (Reference LAPACK/BLAS 3.12.0, gfortran -O2 -fPIC)'
   write(u, '(A)') '# generator: benchmarks/fortran_mesa/gyre_lapack_nan_oracle/gen_gyre_lapack_nan_oracle.f90'
   write(u, '(A)') '# columns: section, id, inputs, outputs'

   pool(1) = mkreal(INT(Z'7FF8000000000000', INT64))
   pool(2) = mkreal(INT(Z'7FF0000000000000', INT64))
   pool(3) = mkreal(INT(Z'8000000000000000', INT64))
   pool(4) = 0._RD
   pool(5) = 1._RD
   pool(6) = 1.E-300_RD
   pool(7) = 1.E300_RD
   pool(8) = mkreal(INT(Z'FFF8000000000000', INT64))
   pool(9) = mkreal(INT(Z'FFF0000000000000', INT64))
   pool(10) = -2._RD

   id = 0
   do i = 1, 10
      do j = 1, 10
         do k = 1, 10
            w = dlapy3(pool(i), pool(j), pool(k))
            id = id + 1
            write(u, '(A,A,I0,A,A,A,A,A,A,A,A)') 'DLAPY3', CHAR(9), id, CHAR(9), &
               hx(pool(i)), ' ', hx(pool(j)), ' ', hx(pool(k)), CHAR(9), hx(w)
         end do
      end do
   end do

   ! DLAPY3P: NaNs with different payloads (a signalling NaN such as
   ! -finit-real=snan leaves, and two quiet payloads), where the nesting of
   ! MAX(XABS, YABS, ZABS) decides which NaN becomes W.
   ppool(1) = mkreal(INT(Z'7FF4000000000000', INT64))
   ppool(2) = mkreal(INT(Z'7FF8000000000001', INT64))
   ppool(3) = mkreal(INT(Z'FFF8000000000002', INT64))
   ppool(4) = 1._RD
   ppool(5) = mkreal(INT(Z'7FF0000000000000', INT64))
   id = 0
   do i = 1, 5
      do j = 1, 5
         do k = 1, 5
            w = dlapy3(ppool(i), ppool(j), ppool(k))
            id = id + 1
            write(u, '(A,A,I0,A,A,A,A,A,A,A,A)') 'DLAPY3P', CHAR(9), id, CHAR(9), &
               hx(ppool(i)), ' ', hx(ppool(j)), ' ', hx(ppool(k)), CHAR(9), hx(w)
         end do
      end do
   end do

   id = 0
   do i = 1, 7
      do j = 1, 7
         do k = 1, 7
            do l = 1, 7
               f = CMPLX(pool(i), pool(j), RD)
               g = CMPLX(pool(k), pool(l), RD)
               call zlartg(f, g, c, s, r)
               id = id + 1
               write(u, '(A,A,I0,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A)') 'ZLARTG', CHAR(9), id, CHAR(9), &
                  hx(REAL(f)), ' ', hx(AIMAG(f)), ' ', hx(REAL(g)), ' ', hx(AIMAG(g)), CHAR(9), &
                  hx(c), ' ', hx(REAL(s)), ' ', hx(AIMAG(s)), ' ', hx(REAL(r)), ' ', hx(AIMAG(r))
            end do
         end do
      end do
   end do

   ! ZLARTGP: as ZLARTG on NaNs with different payloads, a signalling NaN,
   ! zero, one, infinity and a subnormal, so the MAX/MIN order shows in
   ! which NaN reaches the outputs.
   ppool(1) = mkreal(INT(Z'7FF4000000000000', INT64))
   ppool(2) = mkreal(INT(Z'7FF8000000000001', INT64))
   ppool(3) = mkreal(INT(Z'FFF8000000000002', INT64))
   ppool(4) = 1._RD
   ppool(5) = 0._RD
   qpool(1:5) = ppool
   qpool(6) = mkreal(INT(Z'7FF0000000000000', INT64))
   qpool(7) = mkreal(INT(Z'0001000000000000', INT64))
   id = 0
   do i = 1, 7
      do j = 1, 7
         do k = 1, 7
            do l = 1, 7
               f = CMPLX(qpool(i), qpool(j), RD)
               g = CMPLX(qpool(k), qpool(l), RD)
               call zlartg(f, g, c, s, r)
               id = id + 1
               write(u, '(A,A,I0,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A)') 'ZLARTGP', CHAR(9), id, CHAR(9), &
                  hx(qpool(i)), ' ', hx(qpool(j)), ' ', hx(qpool(k)), ' ', hx(qpool(l)), CHAR(9), &
                  hx(c), ' ', hx(REAL(s)), ' ', hx(AIMAG(s)), ' ', hx(REAL(r)), ' ', hx(AIMAG(r))
            end do
         end do
      end do
   end do

   call emit_dznrm2(u)
   call emit_zlassq(u)
   call emit_zlarfg(u)
   call emit_zscal(u)
   call emit_zrot(u)
   call emit_zlaqr1(u)
   call emit_zlaqr0(u)
   call emit_zbdsqr(u)
   call emit_dladiv(u)
   call emit_zgemm(u)
   call emit_zgemv(u)
   call emit_zgerc(u)
   call emit_zlahqr(u)
   call emit_zlaqr3(u)
   call emit_zlaqr5(u)
   call emit_zlaqr0g(u)
   call emit_zdrot(u)
   call emit_zlasr(u)
   call emit_zdscal(u)
   call emit_zdot(u, 'ZDOTC')
   call emit_zdot(u, 'ZDOTU')
   call emit_zaxpy(u)
   call emit_ztrsv(u)
   call emit_zlatrs(u)
   call emit_zgebak(u)
   call emit_ztrevc3(u)
   call emit_zgeev(u)

   close(u)

contains

   function nan_pay(idx) result(x)
      integer, intent(in) :: idx
      real(RD)            :: x
      select case (idx)
      case (1)
         x = mkreal(INT(Z'7FF8000000000001', INT64))
      case (2)
         x = mkreal(INT(Z'FFF8000000000002', INT64))
      case (3)
         x = mkreal(INT(Z'7FF8000000000003', INT64))
      case (4)
         x = mkreal(INT(Z'FFF8000000000004', INT64))
      case (5)
         x = mkreal(INT(Z'7FF8000000000005', INT64))
      case (6)
         x = mkreal(INT(Z'FFF8000000000006', INT64))
      case (7)
         x = mkreal(INT(Z'7FF8000000000007', INT64))
      case (8)
         x = mkreal(INT(Z'7FF4000000000001', INT64))
      case (9)
         x = mkreal(INT(Z'7FF0000000000000', INT64))
      case (10)
         x = mkreal(INT(Z'FFF0000000000000', INT64))
      case (11)
         x = mkreal(INT(Z'8000000000000000', INT64))
      case default
         x = 0._RD
      end select
   end function nan_pay

   subroutine write_c(u, z)
      integer, intent(in)     :: u
      complex(RD), intent(in) :: z
      write(u, '(A,A,A)', advance='no') hx(REAL(z)), ' ', hx(AIMAG(z))
   end subroutine write_c

   subroutine write_vec(u, sect, id, vin, nin, vout, nout)
      integer, intent(in)          :: u, id, nin, nout
      character(*), intent(in)     :: sect
      real(RD), intent(in)         :: vin(:), vout(:)
      integer                      :: m
      write(u, '(A,A,I0,A)', advance='no') TRIM(sect), CHAR(9), id, CHAR(9)
      do m = 1, nin
         if (m > 1) write(u, '(A)', advance='no') ' '
         write(u, '(A)', advance='no') hx(vin(m))
      end do
      write(u, '(A)', advance='no') CHAR(9)
      do m = 1, nout
         if (m > 1) write(u, '(A)', advance='no') ' '
         write(u, '(A)', advance='no') hx(vout(m))
      end do
      write(u, '(A)') ''
   end subroutine write_vec

   subroutine emit_dznrm2(u)
      integer, intent(in) :: u
      real(RD)            :: v(8), vin(6), vout(1)
      complex(RD)         :: x(3)
      integer             :: id, a, b

      v(1) = nan_pay(1)
      v(2) = nan_pay(2)
      v(3) = nan_pay(8)
      v(4) = nan_pay(9)
      v(5) = nan_pay(10)
      v(6) = nan_pay(11)
      v(7) = 0._RD
      v(8) = 1._RD
      id = 0
      do a = 1, 8
         do b = 1, 8
            x(1) = CMPLX(v(a), v(b), RD)
            vin(1) = v(a)
            vin(2) = v(b)
            vout(1) = dznrm2(1, x, 1)
            id = id + 1
            call write_vec(u, 'DZNRM2', id, vin, 2, vout, 1)
         end do
      end do
      ! Two-element cases covering abig/asml mixed with amed = NaN, accumulation
      ! order across elements, and signed-zero cancellation.
      x(1) = CMPLX(1.E200_RD, 0._RD, RD)
      x(2) = CMPLX(nan_pay(1), nan_pay(2), RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(1.E-200_RD, 0._RD, RD)
      x(2) = CMPLX(nan_pay(1), nan_pay(2), RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(1.E-200_RD, 1.E-200_RD, RD)
      x(2) = CMPLX(nan_pay(2), 1.E200_RD, RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(nan_pay(1), 1._RD, RD)
      x(2) = CMPLX(nan_pay(2), 0._RD, RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(1.E200_RD, 1._RD, RD)
      x(2) = CMPLX(nan_pay(1), 1.E-200_RD, RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(nan_pay(11), nan_pay(11), RD)
      x(2) = CMPLX(nan_pay(11), 0._RD, RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(nan_pay(9), 0._RD, RD)
      x(2) = CMPLX(nan_pay(1), nan_pay(2), RD)
      call add_dznrm2_2(u, id, x)
      x(1) = CMPLX(1.E-200_RD, nan_pay(1), RD)
      x(2) = CMPLX(nan_pay(2), 1.E-200_RD, RD)
      call add_dznrm2_2(u, id, x)
   end subroutine emit_dznrm2

   subroutine add_dznrm2_2(u, id, x)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: x(3)
      real(RD)                :: vin(4), vout(1)
      vin(1) = REAL(x(1))
      vin(2) = AIMAG(x(1))
      vin(3) = REAL(x(2))
      vin(4) = AIMAG(x(2))
      vout(1) = dznrm2(2, x, 1)
      id = id + 1
      call write_vec(u, 'DZNRM2', id, vin, 4, vout, 1)
   end subroutine add_dznrm2_2

   subroutine emit_zlassq(u)
      integer, intent(in) :: u
      real(RD)            :: sc(7), sq(7), scl, ssq, vin(6), vout(2)
      complex(RD)         :: x(2)
      integer             :: id, i, j, k

      sc = [nan_pay(1), nan_pay(11), 0._RD, 0.5_RD, 1._RD, 2._RD, 1.E200_RD]
      sq = [nan_pay(2), nan_pay(11), 0._RD, 1.E-200_RD, 1._RD, 1.E200_RD, nan_pay(9)]
      id = 0
      do i = 1, 7
         do j = 1, 7
            do k = 1, 3
               scl = sc(i)
               ssq = sq(j)
               if (k == 1) then
                  x(1) = CMPLX(nan_pay(3), nan_pay(4), RD)
                  x(2) = CMPLX(1._RD, nan_pay(1), RD)
               else if (k == 2) then
                  x(1) = CMPLX(1.E200_RD, 0._RD, RD)
                  x(2) = CMPLX(nan_pay(4), nan_pay(3), RD)
               else
                  x(1) = CMPLX(1.E-200_RD, 0._RD, RD)
                  x(2) = CMPLX(nan_pay(3), nan_pay(11), RD)
               end if
               vin = [scl, ssq, REAL(x(1)), AIMAG(x(1)), REAL(x(2)), AIMAG(x(2))]
               call zlassq(2, x, 1, scl, ssq)
               vout = [scl, ssq]
               id = id + 1
               call write_vec(u, 'ZLASSQ', id, vin, 6, vout, 2)
            end do
         end do
      end do
      ! Signed-zero and extreme-scale accumulation checks
      scl = 1._RD
      ssq = nan_pay(11)
      x(1) = CMPLX(nan_pay(11), nan_pay(11), RD)
      x(2) = CMPLX(0._RD, nan_pay(11), RD)
      vin = [scl, ssq, REAL(x(1)), AIMAG(x(1)), REAL(x(2)), AIMAG(x(2))]
      call zlassq(2, x, 1, scl, ssq)
      vout = [scl, ssq]
      id = id + 1
      call write_vec(u, 'ZLASSQ', id, vin, 6, vout, 2)

      scl = 1.E-305_RD
      ssq = 1._RD
      x(1) = CMPLX(nan_pay(3), 1.E-200_RD, RD)
      x(2) = CMPLX(1.E-200_RD, nan_pay(4), RD)
      vin = [scl, ssq, REAL(x(1)), AIMAG(x(1)), REAL(x(2)), AIMAG(x(2))]
      call zlassq(2, x, 1, scl, ssq)
      vout = [scl, ssq]
      id = id + 1
      call write_vec(u, 'ZLASSQ', id, vin, 6, vout, 2)

      scl = nan_pay(5)
      ssq = 1._RD
      x(1) = CMPLX(nan_pay(1), 1._RD, RD)
      x(2) = CMPLX(1._RD, nan_pay(2), RD)
      vin = [scl, ssq, REAL(x(1)), AIMAG(x(1)), REAL(x(2)), AIMAG(x(2))]
      call zlassq(2, x, 1, scl, ssq)
      vout = [scl, ssq]
      id = id + 1
      call write_vec(u, 'ZLASSQ', id, vin, 6, vout, 2)
   end subroutine emit_zlassq

   subroutine run_zlarfg_case(u, id, alp0, x0)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: alp0, x0
      complex(RD)             :: alp, x(1), tau, alpg, xg(2), taug
      real(RD)                :: vin(4), vout(8)

      alp = alp0
      x(1) = x0
      call zlarfg(2, alp, x, 1, tau)

      alpg = alp0
      xg(1) = x0
      xg(2) = (0._RD, 0._RD)
      call zlarfg(2, alpg, xg, 2, taug)

      vin = [REAL(alp0), AIMAG(alp0), REAL(x0), AIMAG(x0)]
      vout = [REAL(alp), AIMAG(alp), REAL(x(1)), AIMAG(x(1)), &
              REAL(tau), AIMAG(tau), REAL(xg(1)), AIMAG(xg(1))]
      id = id + 1
      call write_vec(u, 'ZLARFG', id, vin, 4, vout, 8)
   end subroutine run_zlarfg_case

   subroutine emit_zlarfg(u)
      integer, intent(in) :: u
      real(RD)            :: a_pool(6), x_pool(4)
      complex(RD)         :: alp, x1
      integer             :: id, i, j, k, l

      a_pool = [nan_pay(1), nan_pay(2), nan_pay(9), nan_pay(11), 1._RD, 1.E-305_RD]
      x_pool = [nan_pay(3), nan_pay(9), 0._RD, 1.E-305_RD]
      id = 0
      do i = 1, 6
         do j = 1, 6
            do k = 1, 4
               do l = 1, 2
                  if (l == 1) then
                     x1 = CMPLX(x_pool(k), nan_pay(4), RD)
                  else
                     x1 = CMPLX(nan_pay(4), x_pool(k), RD)
                  end if
                  alp = CMPLX(a_pool(i), a_pool(j), RD)
                  call run_zlarfg_case(u, id, alp, x1)
               end do
            end do
         end do
      end do
      ! Pure subnormal scaling/unscaling loop + negative-zero xnorm=0
      alp = CMPLX(1.E-305_RD, 1.E-305_RD, RD)
      x1 = CMPLX(1.E-305_RD, nan_pay(11), RD)
      call run_zlarfg_case(u, id, alp, x1)

      alp = CMPLX(nan_pay(11), 0._RD, RD)
      x1 = CMPLX(nan_pay(11), nan_pay(11), RD)
      call run_zlarfg_case(u, id, alp, x1)
   end subroutine emit_zlarfg

   subroutine run_zscal_case(u, id, za, x0)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: za, x0
      complex(RD)             :: xu(1), xg(2)
      real(RD)                :: vin(4), vout(4)

      xu(1) = x0
      call zscal(1, za, xu, 1)

      xg(1) = x0
      xg(2) = (0._RD, 0._RD)
      call zscal(1, za, xg, 2)

      vin = [REAL(za), AIMAG(za), REAL(x0), AIMAG(x0)]
      vout = [REAL(xu(1)), AIMAG(xu(1)), REAL(xg(1)), AIMAG(xg(1))]
      id = id + 1
      call write_vec(u, 'ZSCAL', id, vin, 4, vout, 4)
   end subroutine run_zscal_case

   subroutine emit_zscal(u)
      integer, intent(in) :: u
      real(RD)            :: v(10), neg0, n1p, n1n, n2p, n2n
      integer(INT64)      :: rng
      complex(RD)         :: za, x0
      integer             :: id, i, j, k

      id = 0
      neg0 = mkreal(INT(Z'8000000000000000', INT64))
      n1p = nan_pay(1)
      n1n = mkreal(INT(Z'FFF8000000000001', INT64))
      n2p = nan_pay(3)
      n2n = nan_pay(2)

      ! Structured mixed finite / NaN (both signs) / +-0 / early return
      call run_zscal_case(u, id, CMPLX(0.5_RD, n1p, RD), CMPLX(neg0, n2n, RD))
      call run_zscal_case(u, id, CMPLX(n1n, 0.5_RD, RD), CMPLX(n2p, 0._RD, RD))
      call run_zscal_case(u, id, CMPLX(0.5_RD, n1p, RD), CMPLX(n2n, -0.5_RD, RD))
      call run_zscal_case(u, id, CMPLX(1._RD, 0._RD, RD), CMPLX(n1n, 2._RD, RD))
      call run_zscal_case(u, id, CMPLX(-1._RD, 0._RD, RD), CMPLX(0._RD, neg0, RD))

      v = [0.5_RD, -2._RD, 0._RD, neg0, n1p, n1n, n2p, n2n, nan_pay(9), nan_pay(10)]
      do i = 1, 10
         do j = 1, 10
            za = CMPLX(v(i), v(11 - j), RD)
            x0 = CMPLX(v(j), v(11 - i), RD)
            call run_zscal_case(u, id, za, x0)
         end do
      end do

      rng = INT(Z'517CC1B727220A95', INT64)
      do k = 1, 180
         za = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         x0 = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         call run_zscal_case(u, id, za, x0)
      end do
   end subroutine emit_zscal

   subroutine run_zrot_case(u, id, c, s, cx0, cy0)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      real(RD), intent(in)    :: c
      complex(RD), intent(in) :: s, cx0, cy0
      complex(RD)             :: cxu(1), cyu(1), cxg(2), cyg(1)
      real(RD)                :: vin(7), vout(8)

      cxu(1) = cx0
      cyu(1) = cy0
      call zrot(1, cxu, 1, cyu, 1, c, s)

      cxg(1) = cx0
      cxg(2) = (0._RD, 0._RD)
      cyg(1) = cy0
      call zrot(1, cxg, 2, cyg, 1, c, s)

      vin = [c, REAL(s), AIMAG(s), REAL(cx0), AIMAG(cx0), REAL(cy0), AIMAG(cy0)]
      vout = [REAL(cxu(1)), AIMAG(cxu(1)), REAL(cyu(1)), AIMAG(cyu(1)), &
              REAL(cxg(1)), AIMAG(cxg(1)), REAL(cyg(1)), AIMAG(cyg(1))]
      id = id + 1
      call write_vec(u, 'ZROT', id, vin, 7, vout, 8)
   end subroutine run_zrot_case

   subroutine emit_zrot(u)
      integer, intent(in) :: u
      real(RD)            :: p(6), z(4), sz(4), c, neg0
      complex(RD)         :: s, cx, cy
      integer             :: id, i, j

      id = 0
      neg0 = mkreal(INT(Z'8000000000000000', INT64))
      ! All-distinct payloads covering all 7 inputs
      call run_zrot_case(u, id, nan_pay(1), CMPLX(nan_pay(2), nan_pay(3), RD), &
         CMPLX(nan_pay(4), nan_pay(5), RD), CMPLX(nan_pay(6), nan_pay(7), RD))
      ! Single-zero / Inf / opposite-NaN isolation for each product & sum lane
      p = [nan_pay(1), nan_pay(2), nan_pay(9), nan_pay(11), 0._RD, 1._RD]
      do i = 1, 6
         do j = 1, 6
            c = p(i)
            s = CMPLX(p(j), p(7 - j), RD)
            cx = CMPLX(nan_pay(3), nan_pay(4), RD)
            cy = CMPLX(nan_pay(5), nan_pay(6), RD)
            call run_zrot_case(u, id, c, s, cx, cy)
         end do
      end do
      ! Pinning product dst (a vs b) with zero/finite partner
      z = [0._RD, neg0, nan_pay(1), nan_pay(11)]
      ! c * cx, s * cy with 0/Inf/NaN mixes
      do i = 1, 4
         do j = 1, 4
            call run_zrot_case(u, id, z(i), CMPLX(z(j), nan_pay(3), RD), &
               CMPLX(nan_pay(4), z(j), RD), CMPLX(z(i), nan_pay(5), RD))
            call run_zrot_case(u, id, 1._RD, CMPLX(nan_pay(9), nan_pay(10), RD), &
               CMPLX(z(i), nan_pay(2), RD), CMPLX(z(j), nan_pay(6), RD))
            call run_zrot_case(u, id, nan_pay(1), CMPLX(0._RD, 0._RD, RD), &
               CMPLX(nan_pay(2), z(j), RD), CMPLX(nan_pay(3), z(i), RD))
            call run_zrot_case(u, id, nan_pay(11), CMPLX(nan_pay(11), nan_pay(11), RD), &
               CMPLX(z(i), nan_pay(11), RD), CMPLX(nan_pay(11), z(j), RD))
         end do
      end do
      ! Finite-s/finite-cy (exposes c*cx and c_cx sums), finite-cx.re/cy.re
      ! (exposes cy.im*c, conjs*cx, s*cy lanes), and explicit signed-zero (c,0) widening
      do i = 1, 4
         c = p(i)
         call run_zrot_case(u, id, c, CMPLX(1._RD, 1._RD, RD), &
            CMPLX(nan_pay(3), nan_pay(4), RD), CMPLX(1._RD, 1._RD, RD))
         call run_zrot_case(u, id, c, CMPLX(1._RD, 1._RD, RD), &
            CMPLX(0._RD, nan_pay(4), RD), CMPLX(1._RD, 1._RD, RD))
         call run_zrot_case(u, id, nan_pay(1), CMPLX(1._RD, nan_pay(2), RD), &
            CMPLX(1._RD, nan_pay(3), RD), CMPLX(0._RD, nan_pay(4), RD))
         call run_zrot_case(u, id, 1._RD, CMPLX(1._RD, nan_pay(2), RD), &
            CMPLX(nan_pay(5), nan_pay(6), RD), CMPLX(1._RD, nan_pay(4), RD))
      end do
      sz = [0._RD, neg0, 1._RD, -1._RD]
      do i = 1, 4
         do j = 1, 4
            call run_zrot_case(u, id, sz(i), CMPLX(sz(j), sz(5 - i), RD), &
               CMPLX(neg0, sz(j), RD), CMPLX(sz(5 - j), neg0, RD))
         end do
      end do
      ! Mixed finite / NaN (both signs) / +-0 isolating second-term products
      call run_zrot_case(u, id, neg0, CMPLX(nan_pay(2), nan_pay(4), RD), &
         CMPLX(nan_pay(4), nan_pay(1), RD), CMPLX(0.5_RD, 0.5_RD, RD))
      call run_zrot_case(u, id, -2._RD, CMPLX(nan_pay(4), 0.5_RD, RD), &
         CMPLX(nan_pay(4), -3._RD, RD), CMPLX(-3._RD, nan_pay(1), RD))
      call run_zrot_case(u, id, 0.5_RD, CMPLX(nan_pay(1), 0.25_RD, RD), &
         CMPLX(-0.5_RD, nan_pay(2), RD), CMPLX(1._RD, nan_pay(3), RD))
      call run_zrot_case(u, id, -0.25_RD, CMPLX(0.5_RD, nan_pay(3), RD), &
         CMPLX(nan_pay(5), -0.5_RD, RD), CMPLX(nan_pay(6), 1._RD, RD))
      ! Expose cx.re * (-s.im) while keeping cx.im * s.re finite
      call run_zrot_case(u, id, 1._RD, CMPLX(1._RD, nan_pay(1), RD), &
         CMPLX(nan_pay(2), 1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zrot_case(u, id, 1._RD, CMPLX(1._RD, nan_pay(2), RD), &
         CMPLX(nan_pay(1), -1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call emit_zrot_prng(u, id)
   end subroutine emit_zrot

   subroutine emit_zrot_prng(u, id)
      integer, intent(in)    :: u
      integer, intent(inout) :: id
      integer(INT64)         :: rng
      integer                :: k
      real(RD)               :: c
      complex(RD)            :: s, cx, cy

      rng = INT(Z'A3C59AC3B1E47D29', INT64)
      do k = 1, 250
         c = rand_mix(rng)
         s = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         cx = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         cy = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         call run_zrot_case(u, id, c, s, cx, cy)
      end do
   end subroutine emit_zrot_prng

   subroutine run_zlaqr1_2(u, id, h, s1, s2)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: h(2, 2), s1, s2
      complex(RD)             :: v(2)
      real(RD)                :: vin(12), vout(4)

      call zlaqr1(2, h, 2, s1, s2, v)
      vin = [REAL(h(1,1)), AIMAG(h(1,1)), REAL(h(2,1)), AIMAG(h(2,1)), &
             REAL(h(1,2)), AIMAG(h(1,2)), REAL(h(2,2)), AIMAG(h(2,2)), &
             REAL(s1), AIMAG(s1), REAL(s2), AIMAG(s2)]
      vout = [REAL(v(1)), AIMAG(v(1)), REAL(v(2)), AIMAG(v(2))]
      id = id + 1
      call write_vec(u, 'ZLAQR1', id, vin, 12, vout, 4)
   end subroutine run_zlaqr1_2

   subroutine run_zlaqr1_3(u, id, h, s1, s2)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: h(3, 3), s1, s2
      complex(RD)             :: v(3)
      real(RD)                :: vin(22), vout(6)

      call zlaqr1(3, h, 3, s1, s2, v)
      vin = [REAL(h(1,1)), AIMAG(h(1,1)), REAL(h(2,1)), AIMAG(h(2,1)), REAL(h(3,1)), AIMAG(h(3,1)), &
             REAL(h(1,2)), AIMAG(h(1,2)), REAL(h(2,2)), AIMAG(h(2,2)), REAL(h(3,2)), AIMAG(h(3,2)), &
             REAL(h(1,3)), AIMAG(h(1,3)), REAL(h(2,3)), AIMAG(h(2,3)), REAL(h(3,3)), AIMAG(h(3,3)), &
             REAL(s1), AIMAG(s1), REAL(s2), AIMAG(s2)]
      vout = [REAL(v(1)), AIMAG(v(1)), REAL(v(2)), AIMAG(v(2)), REAL(v(3)), AIMAG(v(3))]
      id = id + 1
      call write_vec(u, 'ZLAQR1', id, vin, 22, vout, 6)
   end subroutine run_zlaqr1_3

   subroutine emit_zlaqr1(u)
      integer, intent(in) :: u
      complex(RD)         :: h2(2, 2), h3(3, 3), s1, s2
      real(RD)            :: p(5)
      integer             :: id, i, j

      id = 0
      p = [nan_pay(1), nan_pay(2), nan_pay(9), nan_pay(11), 1._RD]
      ! n = 2: finite-s payload pins (all downstream complex products/sums)
      do i = 1, 5
         do j = 1, 5
            h2(1, 1) = CMPLX(1._RD, 2._RD, RD)
            h2(2, 1) = CMPLX(0.5_RD, -1._RD, RD)
            h2(1, 2) = CMPLX(p(i), nan_pay(3), RD)
            h2(2, 2) = CMPLX(nan_pay(4), p(j), RD)
            s1 = CMPLX(nan_pay(5), p(i), RD)
            s2 = CMPLX(0._RD, 0._RD, RD)
            call run_zlaqr1_2(u, id, h2, s1, s2)
         end do
      end do
      ! n = 2: NaN/Inf in s accumulation & Smith div
      do i = 1, 5
         h2(1, 1) = CMPLX(p(i), nan_pay(2), RD)
         h2(2, 1) = CMPLX(nan_pay(3), nan_pay(4), RD)
         h2(1, 2) = CMPLX(nan_pay(5), 1._RD, RD)
         h2(2, 2) = CMPLX(nan_pay(6), 1._RD, RD)
         s1 = CMPLX(nan_pay(7), nan_pay(8), RD)
         s2 = CMPLX(nan_pay(1), p(i), RD)
         call run_zlaqr1_2(u, id, h2, s1, s2)

         h2(1, 1) = CMPLX(0._RD, 0._RD, RD)
         h2(2, 1) = CMPLX(nan_pay(9), nan_pay(10), RD)
         h2(1, 2) = CMPLX(1._RD, nan_pay(1), RD)
         h2(2, 2) = CMPLX(nan_pay(2), 1._RD, RD)
         s1 = CMPLX(nan_pay(11), nan_pay(11), RD)
         s2 = CMPLX(0._RD, 0._RD, RD)
         call run_zlaqr1_2(u, id, h2, s1, s2)
      end do
      ! n = 2 signed zero (s = 0)
      h2 = CMPLX(nan_pay(11), nan_pay(11), RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(nan_pay(11), nan_pay(11), RD), CMPLX(nan_pay(11), nan_pay(11), RD))

      ! n = 3: finite-s payload pins
      do i = 1, 5
         do j = 1, 5
            h3 = (0._RD, 0._RD)
            h3(1, 1) = CMPLX(1._RD, 0.5_RD, RD)
            h3(2, 1) = CMPLX(0.25_RD, -0.5_RD, RD)
            h3(3, 1) = CMPLX(0.125_RD, 0.75_RD, RD)
            h3(1, 2) = CMPLX(p(i), nan_pay(1), RD)
            h3(2, 2) = CMPLX(nan_pay(2), p(j), RD)
            h3(3, 2) = CMPLX(nan_pay(3), p(i), RD)
            h3(1, 3) = CMPLX(p(j), nan_pay(4), RD)
            h3(2, 3) = CMPLX(nan_pay(5), p(i), RD)
            h3(3, 3) = CMPLX(nan_pay(6), nan_pay(7), RD)
            s1 = CMPLX(p(i), nan_pay(2), RD)
            s2 = CMPLX(0._RD, 0._RD, RD)
            call run_zlaqr1_3(u, id, h3, s1, s2)
         end do
      end do
      ! n = 3: NaN/Inf in s (h11, s2, h21, h31) & Smith div
      do i = 1, 5
         h3(1, 1) = CMPLX(p(i), nan_pay(1), RD)
         h3(2, 1) = CMPLX(nan_pay(2), nan_pay(3), RD)
         h3(3, 1) = CMPLX(nan_pay(4), nan_pay(5), RD)
         h3(1, 2) = CMPLX(nan_pay(6), 1._RD, RD)
         h3(2, 2) = CMPLX(1._RD, nan_pay(7), RD)
         h3(3, 2) = CMPLX(nan_pay(8), 1._RD, RD)
         h3(1, 3) = CMPLX(nan_pay(1), 2._RD, RD)
         h3(2, 3) = CMPLX(2._RD, nan_pay(2), RD)
         h3(3, 3) = CMPLX(nan_pay(3), nan_pay(4), RD)
         s1 = CMPLX(nan_pay(5), nan_pay(6), RD)
         s2 = CMPLX(nan_pay(7), p(i), RD)
         call run_zlaqr1_3(u, id, h3, s1, s2)

         h3(1, 1) = CMPLX(1._RD, nan_pay(9), RD)
         h3(2, 1) = CMPLX(nan_pay(9), 1._RD, RD)
         h3(3, 1) = CMPLX(nan_pay(10), 0._RD, RD)
         call run_zlaqr1_3(u, id, h3, s1, CMPLX(0._RD, 0._RD, RD))
      end do
      ! Finite h21/h31 with distinct-NaN d11_s2 (exposes s11=|im|+|re| & n=3 d11_s2_s)
      h2(1, 1) = CMPLX(nan_pay(1), nan_pay(2), RD)
      h2(2, 1) = CMPLX(1._RD, 0._RD, RD)
      h2(1, 2) = CMPLX(0._RD, 0._RD, RD)
      h2(2, 2) = CMPLX(1._RD, 0._RD, RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))
      h2(1, 1) = CMPLX(nan_pay(2), nan_pay(1), RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = (0._RD, 0._RD)
      h3(1, 1) = CMPLX(nan_pay(1), nan_pay(2), RD)
      h3(2, 1) = CMPLX(1._RD, 0._RD, RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))
      h3(1, 1) = CMPLX(nan_pay(2), nan_pay(1), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))
      ! n = 3 signed zero (s = 0)
      h3 = CMPLX(nan_pay(11), nan_pay(11), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(nan_pay(11), nan_pay(11), RD), CMPLX(nan_pay(11), nan_pay(11), RD))
      call emit_zlaqr1_mixed(u, id)
   end subroutine emit_zlaqr1

   subroutine emit_zlaqr1_mixed(u, id)
      integer, intent(in)    :: u
      integer, intent(inout) :: id
      complex(RD)            :: h2(2, 2), h3(3, 3), s1, s2
      real(RD)               :: n1p, n1n, n2p, n2n, infp, infn
      integer(INT64)         :: rng
      integer                :: k, si

      n1p = nan_pay(1)
      n1n = mkreal(INT(Z'FFF8000000000001', INT64))
      n2p = nan_pay(3)
      n2n = nan_pay(2)
      infp = nan_pay(9)
      infn = nan_pay(10)

      ! Both NaN signs with selective finite terms to isolate ratio and sum lanes
      do si = 1, 2
         if (si == 1) then
            h2(2, 1) = CMPLX(n1n, 0.5_RD, RD)
         else
            h2(2, 1) = CMPLX(0.5_RD, n1n, RD)
         end if
         h2(1, 1) = CMPLX(1._RD, -0.5_RD, RD)
         h2(1, 2) = CMPLX(n2p, n2n, RD)
         h2(2, 2) = CMPLX(n1p, -2._RD, RD)
         s1 = CMPLX(n1n, 1._RD, RD)
         s2 = CMPLX(0.5_RD, n2n, RD)
         call run_zlaqr1_2(u, id, h2, s1, s2)
      end do

      do si = 1, 4
         h3 = (0._RD, 0._RD)
         h3(1, 1) = CMPLX(1._RD, 0.5_RD, RD)
         h3(2, 1) = CMPLX(0.5_RD, -0.5_RD, RD)
         h3(3, 1) = CMPLX(0.25_RD, 0.75_RD, RD)
         if (si == 1) h3(3, 1) = CMPLX(n1n, 0.5_RD, RD)
         if (si == 2) h3(2, 1) = CMPLX(0.5_RD, n1n, RD)
         if (si == 3) h3(1, 1) = CMPLX(n1p, 0.5_RD, RD)
         if (si == 4) h3(1, 1) = CMPLX(infp, 0._RD, RD)
         h3(1, 2) = CMPLX(0.5_RD, n2p, RD)
         h3(2, 2) = CMPLX(n1n, n2n, RD)
         h3(3, 2) = CMPLX(1._RD, n2p, RD)
         h3(1, 3) = CMPLX(n2p, 0.5_RD, RD)
         h3(2, 3) = CMPLX(0.5_RD, n2n, RD)
         h3(3, 3) = CMPLX(n2p, n1p, RD)
         s1 = CMPLX(0.5_RD, n2n, RD)
         s2 = CMPLX(-0.5_RD, 0.25_RD, RD)
         if (si == 4) s2 = CMPLX(infn, 0._RD, RD)
         call run_zlaqr1_3(u, id, h3, s1, s2)
      end do

      ! Single +Inf isolation rows for n=2 (d11_s2_s/p2) and n=3 (p0, p1+r2, p2+q2)
      h2(1, 1) = CMPLX(infp, 0._RD, RD)
      h2(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h2(1, 2) = CMPLX(1._RD, 1._RD, RD)
      h2(2, 2) = CMPLX(1._RD, 0._RD, RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(n1p, n2p, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(infp, 0._RD, RD)
      h3(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(3, 1) = CMPLX(1._RD, 1._RD, RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(n1p, n2p, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(2, 1) = CMPLX(infp, 0._RD, RD)
      h3(3, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(1, 2) = CMPLX(n1p, n2p, RD)
      h3(3, 2) = CMPLX(nan_pay(5), nan_pay(6), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(1._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(3, 1) = CMPLX(infp, 0._RD, RD)
      h3(1, 3) = CMPLX(n1p, n2p, RD)
      h3(2, 3) = CMPLX(nan_pay(5), nan_pay(6), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(1._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      ! Isolate normalized .im=0 with .re=NaN via s=(+Inf,0) to pin second-term muls
      h2(1, 1) = CMPLX(1._RD, 0._RD, RD)
      h2(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h2(1, 2) = CMPLX(1._RD, n1p, RD)
      h2(2, 2) = CMPLX(1._RD, 0._RD, RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(0._RD, n2p, RD), CMPLX(infp, 0._RD, RD))

      h2(1, 1) = CMPLX(1._RD, 0._RD, RD)
      h2(2, 1) = CMPLX(infp, 0._RD, RD)
      h2(1, 2) = CMPLX(1._RD, n1p, RD)
      h2(2, 2) = CMPLX(1._RD, n2p, RD)
      call run_zlaqr1_2(u, id, h2, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(1._RD, 0._RD, RD)
      h3(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(3, 1) = CMPLX(1._RD, 1._RD, RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(0._RD, n2p, RD), CMPLX(infp, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(1._RD, 0._RD, RD)
      h3(2, 1) = CMPLX(infp, 0._RD, RD)
      h3(3, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(1, 2) = CMPLX(1._RD, n1p, RD)
      h3(2, 2) = CMPLX(1._RD, n2p, RD)
      h3(3, 2) = CMPLX(1._RD, nan_pay(5), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      h3 = CMPLX(1._RD, 0.5_RD, RD)
      h3(1, 1) = CMPLX(1._RD, 0._RD, RD)
      h3(2, 1) = CMPLX(1._RD, 1._RD, RD)
      h3(3, 1) = CMPLX(infp, 0._RD, RD)
      h3(1, 3) = CMPLX(1._RD, n1p, RD)
      h3(2, 3) = CMPLX(1._RD, n2p, RD)
      h3(3, 3) = CMPLX(1._RD, nan_pay(5), RD)
      call run_zlaqr1_3(u, id, h3, CMPLX(0._RD, 0._RD, RD), CMPLX(0._RD, 0._RD, RD))

      rng = INT(Z'7F4A7C159E3779B9', INT64)
      do k = 1, 200
         if (k <= 150) then
            h2(1, 1) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h2(2, 1) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h2(1, 2) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h2(2, 2) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            s1 = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            s2 = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
         else
            h2(1, 1) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h2(2, 1) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h2(1, 2) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h2(2, 2) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            s1 = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            s2 = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         end if
         call run_zlaqr1_2(u, id, h2, s1, s2)
      end do
      do k = 1, 250
         if (k <= 200) then
            h3(1, 1) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(2, 1) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(3, 1) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(1, 2) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(2, 2) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(3, 2) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(1, 3) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(2, 3) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            h3(3, 3) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            s1 = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            s2 = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
         else
            h3(1, 1) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(2, 1) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(3, 1) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(1, 2) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(2, 2) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(3, 2) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(1, 3) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(2, 3) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            h3(3, 3) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            s1 = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            s2 = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         end if
         call run_zlaqr1_3(u, id, h3, s1, s2)
      end do
   end subroutine emit_zlaqr1_mixed

   subroutine run_zlaqr0_case(u, id, defl_hi, h00, h10, h01, h11)
      integer, intent(in)     :: u, defl_hi
      integer, intent(inout)  :: id
      complex(RD), intent(in) :: h00, h10, h01, h11
      integer                 :: k, info
      complex(RD)             :: h(16, 16), w(16), zdum(1, 1), work(256)
      real(RD)                :: vin(9), vout(33)

      h = (0._RD, 0._RD)
      do k = 1, 15
         h(k + 1, k) = (1._RD, 0._RD)
      end do
      h(1, 16) = (1._RD, 0._RD)
      if (defl_hi /= 0) then
         h(16, 15) = (0._RD, 0._RD)
         h(1, 16) = (0._RD, 0._RD)
         h(1, 15) = (1._RD, 0._RD)
         h(16, 16) = (0._RD, 0._RD)
         h(14, 14) = h00
         h(15, 14) = h10
         h(14, 15) = h01
         h(15, 15) = h11
      else
         h(15, 15) = h00
         h(16, 15) = h10
         h(15, 16) = h01
         h(16, 16) = h11
      end if
      w = (0._RD, 0._RD)
      work = (0._RD, 0._RD)

      call zlaqr0(.true., .false., 16, 1, 16, h, 16, w, 1, 1, zdum, 1, work, 256, info)

      vin(1) = DBLE(defl_hi)
      vin(2) = REAL(h00); vin(3) = AIMAG(h00)
      vin(4) = REAL(h10); vin(5) = AIMAG(h10)
      vin(6) = REAL(h01); vin(7) = AIMAG(h01)
      vin(8) = REAL(h11); vin(9) = AIMAG(h11)

      vout(1) = DBLE(info)
      do k = 1, 16
         vout(1 + 2 * (k - 1) + 1) = REAL(w(k))
         vout(1 + 2 * (k - 1) + 2) = AIMAG(w(k))
      end do
      id = id + 1
      call write_vec(u, 'ZLAQR0', id, vin, 9, vout, 33)
   end subroutine run_zlaqr0_case

   subroutine emit_zlaqr0(u)
      integer, intent(in) :: u
      integer             :: id, dflag, k
      complex(RD)         :: c1, c2, c3, c4

      id = 0
      ! Trailing 2x2 overrides on H(15:16,15:16) (WILK1, defl_hi=0) and
      ! H(14:15,14:15) (2x2 fallback, defl_hi=1), keeping all 4 entries NaN so
      ! unrouted zlaqr5 does not introduce finite sign discrepancies into w.
      do dflag = 0, 1
         call run_zlaqr0_case(u, id, dflag, &
            CMPLX(nan_pay(1), nan_pay(2), RD), CMPLX(nan_pay(3), nan_pay(4), RD), &
            CMPLX(nan_pay(5), nan_pay(6), RD), CMPLX(nan_pay(7), nan_pay(8), RD))
         call run_zlaqr0_case(u, id, dflag, &
            CMPLX(nan_pay(8), nan_pay(7), RD), CMPLX(nan_pay(6), nan_pay(5), RD), &
            CMPLX(nan_pay(4), nan_pay(3), RD), CMPLX(nan_pay(2), nan_pay(1), RD))
         call run_zlaqr0_case(u, id, dflag, &
            CMPLX(nan_pay(2), nan_pay(1), RD), CMPLX(nan_pay(4), nan_pay(3), RD), &
            CMPLX(nan_pay(6), nan_pay(5), RD), CMPLX(nan_pay(8), nan_pay(7), RD))
         do k = 1, 5
            c1 = CMPLX(nan_pay(MOD(k - 1, 8) + 1), nan_pay(MOD(k, 8) + 1), RD)
            c2 = CMPLX(nan_pay(MOD(k + 1, 8) + 1), nan_pay(MOD(k + 2, 8) + 1), RD)
            c3 = CMPLX(nan_pay(MOD(k + 3, 8) + 1), nan_pay(MOD(k + 4, 8) + 1), RD)
            c4 = CMPLX(nan_pay(MOD(k + 5, 8) + 1), nan_pay(MOD(k + 6, 8) + 1), RD)
            call run_zlaqr0_case(u, id, dflag, c1, c2, c3, c4)
         end do
      end do

      ! Mixed finite, signed-zero, Inf, and distinct-NaN rows for #1983.
      ! Row 17 reproduces the WILK1/zlaqr5 divergence where h01 and h11 carry
      ! distinct NaNs alongside finite h00 and signed-zero h10/h01/h11 halves.
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(0._RD, 1._RD, RD), &
         CMPLX(nan_pay(11), 0._RD, RD), &
         CMPLX(nan_pay(11), mkreal(INT(Z'FFF800000000D0D0', INT64)), RD), &
         CMPLX(0._RD, mkreal(INT(Z'7FF8000000000A0A', INT64)), RD))
      ! Row 18: WILK1 shift with -0.0 in h_diag.im (pins 0.0 + h_diag.im).
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(1._RD, 0._RD, RD), &
         CMPLX(nan_pay(1), 0._RD, RD), &
         CMPLX(0._RD, 1._RD, RD), &
         CMPLX(1._RD, nan_pay(11), RD))
      ! Rows 19..24: defl_hi = 0 mixed NaN/finite/Inf/signed-zero cases.
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(nan_pay(1), 1._RD, RD), CMPLX(0.5_RD, nan_pay(2), RD), &
         CMPLX(nan_pay(3), -0.5_RD, RD), CMPLX(2._RD, nan_pay(4), RD))
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(2._RD, nan_pay(2), RD), CMPLX(nan_pay(3), 0.25_RD, RD), &
         CMPLX(-0.25_RD, nan_pay(4), RD), CMPLX(nan_pay(1), -1._RD, RD))
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(nan_pay(11), nan_pay(1), RD), CMPLX(1._RD, nan_pay(11), RD), &
         CMPLX(nan_pay(2), 0.5_RD, RD), CMPLX(-1._RD, nan_pay(3), RD))
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(1._RD, 2._RD, RD), CMPLX(3._RD, -1._RD, RD), &
         CMPLX(nan_pay(5), nan_pay(6), RD), CMPLX(nan_pay(7), nan_pay(8), RD))
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(nan_pay(9), 1._RD, RD), CMPLX(nan_pay(1), 0._RD, RD), &
         CMPLX(0._RD, nan_pay(2), RD), CMPLX(nan_pay(10), -1._RD, RD))
      call run_zlaqr0_case(u, id, 0, &
         CMPLX(-0.5_RD, nan_pay(1), RD), CMPLX(nan_pay(2), -0.25_RD, RD), &
         CMPLX(1._RD, nan_pay(11), RD), CMPLX(nan_pay(11), 2._RD, RD))
      ! Rows 25..32: defl_hi = 1 mixed 2x2 fallback targeting aa/dd/tr2/rtdisc/z*ratio.
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(nan_pay(1), 1._RD, RD), CMPLX(nan_pay(2), nan_pay(3), RD), &
         CMPLX(1._RD, nan_pay(4), RD), CMPLX(nan_pay(5), 2._RD, RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(2._RD, nan_pay(2), RD), CMPLX(0.5_RD, -0.25_RD, RD), &
         CMPLX(nan_pay(6), 1._RD, RD), CMPLX(-1._RD, nan_pay(3), RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(nan_pay(11), nan_pay(1), RD), CMPLX(nan_pay(2), 0._RD, RD), &
         CMPLX(nan_pay(3), nan_pay(11), RD), CMPLX(0._RD, nan_pay(4), RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(nan_pay(1), nan_pay(11), RD), CMPLX(-0.5_RD, 0.25_RD, RD), &
         CMPLX(0.25_RD, -0.5_RD, RD), CMPLX(nan_pay(2), 0._RD, RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(1._RD, 2._RD, RD), CMPLX(3._RD, -1._RD, RD), &
         CMPLX(nan_pay(1), nan_pay(2), RD), CMPLX(nan_pay(3), nan_pay(4), RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(nan_pay(4), nan_pay(3), RD), CMPLX(nan_pay(2), nan_pay(1), RD), &
         CMPLX(-1._RD, 0.5_RD, RD), CMPLX(2._RD, -0.5_RD, RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(nan_pay(9), 1._RD, RD), CMPLX(nan_pay(1), nan_pay(2), RD), &
         CMPLX(nan_pay(3), nan_pay(4), RD), CMPLX(nan_pay(10), -1._RD, RD))
      call run_zlaqr0_case(u, id, 1, &
         CMPLX(1._RD, nan_pay(11), RD), CMPLX(nan_pay(1), 0.5_RD, RD), &
         CMPLX(0.5_RD, nan_pay(2), RD), CMPLX(1._RD, 0._RD, RD))
   end subroutine emit_zlaqr0

   subroutine run_zbdsqr_case(u, id, is_lo, d0, e0)
      integer, intent(in)  :: u, is_lo
      integer, intent(inout) :: id
      real(RD), intent(in) :: d0(4), e0(3)
      real(RD)             :: d(4), e(3), rwork(16), vin(8), vout(24)
      complex(RD)          :: vt(4, 1), uvec(1, 4), c(1, 1)
      character(1)         :: uplo
      integer              :: k, info

      uplo = 'U'
      if (is_lo /= 0) uplo = 'L'
      d = d0
      e = e0
      vt = (0._RD, 0._RD)
      uvec = (0._RD, 0._RD)
      do k = 1, 4
         vt(k, 1) = (1._RD, 0._RD)
         uvec(1, k) = (1._RD, 0._RD)
      end do
      call zbdsqr(uplo, 4, 1, 1, 0, d, e, vt, 4, uvec, 1, c, 1, rwork, info)

      vin = [DBLE(is_lo), d0(1), d0(2), d0(3), d0(4), e0(1), e0(2), e0(3)]
      vout(1) = DBLE(info)
      vout(2:5) = d
      vout(6:8) = e
      do k = 1, 4
         vout(8 + 2 * (k - 1) + 1) = REAL(vt(k, 1))
         vout(8 + 2 * (k - 1) + 2) = AIMAG(vt(k, 1))
         vout(16 + 2 * (k - 1) + 1) = REAL(uvec(1, k))
         vout(16 + 2 * (k - 1) + 2) = AIMAG(uvec(1, k))
      end do
      id = id + 1
      call write_vec(u, 'ZBDSQR', id, vin, 8, vout, 24)
   end subroutine run_zbdsqr_case

   subroutine emit_zbdsqr(u)
      integer, intent(in) :: u
      real(RD)            :: d0(4), e0(3)
      integer             :: id, i, lo

      id = 0
      do lo = 0, 1
         ! Shifted QR top->bottom (|d(1)| >= |d(4)|) with distinct NaN payloads & finite signs
         d0 = [10._RD, nan_pay(1), nan_pay(2), 1._RD]
         e0 = [nan_pay(3), 1._RD, 0.5_RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [-10._RD, nan_pay(4), nan_pay(5), -1._RD]
         e0 = [nan_pay(6), -1._RD, 0.5_RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [nan_pay(1), 2._RD, nan_pay(2), 1._RD]
         e0 = [1._RD, nan_pay(3), 0.5_RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         ! Shifted QR bottom->top (|d(1)| < |d(4)|) with distinct NaNs & finite/signed ends
         d0 = [1._RD, nan_pay(1), nan_pay(2), 10._RD]
         e0 = [0.5_RD, 1._RD, nan_pay(3)]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [-1._RD, nan_pay(4), nan_pay(5), -10._RD]
         e0 = [0.5_RD, -1._RD, nan_pay(6)]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [1._RD, 2._RD, nan_pay(1), nan_pay(2)]
         e0 = [0.5_RD, nan_pay(3), 1._RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         ! Zero-shift QR top->bottom & bottom->top (huge finite end forces q^2 < eps -> shift=0
         ! while interior d/e carry distinct NaNs)
         d0 = [1.E20_RD, nan_pay(1), 1._RD, 1._RD]
         e0 = [nan_pay(2), 1._RD, 1._RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [1.E20_RD, nan_pay(3), nan_pay(4), 1._RD]
         e0 = [nan_pay(5), 1._RD, nan_pay(6)]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [1._RD, 1._RD, nan_pay(1), 1.E20_RD]
         e0 = [1._RD, 1._RD, nan_pay(2)]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [1._RD, nan_pay(3), nan_pay(4), 1.E20_RD]
         e0 = [nan_pay(5), 1._RD, nan_pay(6)]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         ! Lower-to-upper / split-scan / distinct NaNs
         do i = 1, 4
            d0 = [nan_pay(i), nan_pay(i + 2), 3._RD, nan_pay(i + 4)]
            e0 = [nan_pay(i + 1), 1._RD, 0.25_RD]
            call run_zbdsqr_case(u, id, lo, d0, e0)
         end do
         d0 = [nan_pay(11), -2._RD, nan_pay(11), 0._RD]
         e0 = [nan_pay(11), 1._RD, nan_pay(11)]
         call run_zbdsqr_case(u, id, lo, d0, e0)
      end do
      call emit_zbdsqr_mixed(u, id)
   end subroutine emit_zbdsqr

   subroutine emit_zbdsqr_mixed(u, id)
      integer, intent(in)    :: u
      integer, intent(inout) :: id
      real(RD)               :: d0(4), e0(3)
      integer(INT64)         :: rng, rng_k
      integer                :: lo, idx, k, sidx
      logical                :: skip

      ! Targeted non-hanging rows exposing sminoa min (1474), thresh max (1481),
      ! smin mins (1604, 1625), and zero-shift sweep products (1682, 1726)
      do lo = 0, 1
         d0 = [1.E-295_RD, nan_pay(2), 1._RD, 10._RD]
         e0 = [1.E-300_RD, 1._RD, 1._RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [10._RD, nan_pay(2), 1._RD, 1._RD]
         e0 = [0.5_RD, 1.E-15_RD, 0.5_RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)

         d0 = [0._RD, nan_pay(2), 1._RD, 100._RD]
         e0 = [1._RD, 1._RD, 1._RD]
         call run_zbdsqr_case(u, id, lo, d0, e0)
      end do

      d0 = [-1._RD, 1.E200_RD, nan_pay(8), 1.E-20_RD]
      e0 = [1.E200_RD, nan_pay(2), mkreal(INT(Z'FFF4000000000002', INT64))]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [1.E20_RD, 1._RD, nan_pay(4), 1._RD]
      e0 = [1.E20_RD, 1.E200_RD, -1._RD]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [1.E-20_RD, nan_pay(3), 0.5_RD, 1.E-200_RD]
      e0 = [nan_pay(9), mkreal(INT(Z'FFF8000000000001', INT64)), 1.E200_RD]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [10._RD, 1._RD, nan_pay(3), 1._RD]
      e0 = [1._RD, nan_pay(2), nan_pay(1)]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [1.E20_RD, 1._RD, nan_pay(2), nan_pay(3)]
      e0 = [1.E20_RD, 1.E200_RD, 1._RD]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [1.E20_RD, 1._RD, 1._RD, nan_pay(4)]
      e0 = [1.E20_RD, nan_pay(1), 1._RD]
      call run_zbdsqr_case(u, id, 0, d0, e0)

      d0 = [nan_pay(1), 1._RD, 1._RD, 1.E20_RD]
      e0 = [1._RD, nan_pay(3), 1._RD]
      call run_zbdsqr_case(u, id, 1, d0, e0)

      ! Pre-screened non-hanging PRNG mixed rows (U and L); skips the upstream
      ! zbdsqr convergence hang where thresh=NaN and |e|<=mu*tol sets e=0.
      rng = INT(Z'9E3779B97F4A7C15', INT64)
      do sidx = 1, 220
         do k = 1, 10
            call next_xorshift64(rng)
         end do
         rng_k = rng
         do k = 1, 4
            call pick_bdsqr_val(rng_k, d0(k))
         end do
         do k = 1, 3
            call pick_bdsqr_val(rng_k, e0(k))
         end do
         skip = ANY(sidx == [1, 4, 10, 14, 18, 20, 21, 28, 39, 43, 52, 54, &
            58, 59, 62, 63, 66, 70, 76, 81, 87, 88, 103, 117, 122, 123, 124, &
            127, 133, 136, 137, 139, 141, 142, 144, 154, 155, 159, 161, 168, &
            171, 174, 176, 177, 198, 206, 209])
         if (.not. skip) then
            idx = MOD(sidx, 2)
            call run_zbdsqr_case(u, id, idx, d0, e0)
         end if
      end do
   end subroutine emit_zbdsqr_mixed

   subroutine run_zdrot_case(u, id, c, s, cx0, cy0)
      integer, intent(in)     :: u
      integer, intent(inout)  :: id
      real(RD), intent(in)    :: c, s
      complex(RD), intent(in) :: cx0, cy0
      complex(RD)             :: cxu(1), cyu(1), cxg(2), cyg(1)
      real(RD)                :: vin(6), vout(8)

      cxu(1) = cx0
      cyu(1) = cy0
      call zdrot(1, cxu, 1, cyu, 1, c, s)

      cxg(1) = cx0
      cxg(2) = (0._RD, 0._RD)
      cyg(1) = cy0
      call zdrot(1, cxg, 2, cyg, 1, c, s)

      vin = [c, s, REAL(cx0), AIMAG(cx0), REAL(cy0), AIMAG(cy0)]
      vout = [REAL(cxu(1)), AIMAG(cxu(1)), REAL(cyu(1)), AIMAG(cyu(1)), &
              REAL(cxg(1)), AIMAG(cxg(1)), REAL(cyg(1)), AIMAG(cyg(1))]
      id = id + 1
      call write_vec(u, 'ZDROT', id, vin, 6, vout, 8)
   end subroutine run_zdrot_case

   subroutine emit_zdrot(u)
      integer, intent(in) :: u
      real(RD)            :: sz(4), neg0, infp, n1, n2, n3, n4, n5, n6
      integer(INT64)      :: rng
      integer             :: id, i, j, k

      id = 0
      neg0 = nan_pay(11)
      infp = nan_pay(9)
      n1 = nan_pay(1)
      n2 = nan_pay(2)
      n3 = nan_pay(3)
      n4 = nan_pay(4)
      n5 = nan_pay(5)
      n6 = nan_pay(6)

      ! All-distinct NaN payloads
      call run_zdrot_case(u, id, n1, n2, CMPLX(n3, n4, RD), CMPLX(n5, n6, RD))
      ! Single-term and widened-zero isolation (unit and general stride)
      call run_zdrot_case(u, id, n1, 0._RD, CMPLX(n2, 1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, n1, 0._RD, CMPLX(1._RD, n2, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, n1, 0._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(n2, 1._RD, RD))
      call run_zdrot_case(u, id, n1, 0._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(1._RD, n2, RD))
      call run_zdrot_case(u, id, 0._RD, n1, CMPLX(n2, 1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 0._RD, n1, CMPLX(1._RD, n2, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 0._RD, n1, CMPLX(0._RD, 0._RD, RD), CMPLX(n2, 1._RD, RD))
      call run_zdrot_case(u, id, 0._RD, n1, CMPLX(0._RD, 0._RD, RD), CMPLX(1._RD, n2, RD))
      call run_zdrot_case(u, id, 1._RD, 1._RD, CMPLX(n1, n2, RD), CMPLX(n3, n4, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(infp, 1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(1._RD, infp, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(infp, 1._RD, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(1._RD, infp, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(infp, 1._RD, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(1._RD, infp, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(infp, 1._RD, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(1._RD, infp, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(infp, n1, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 2._RD, 0._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(infp, n1, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(infp, n1, RD), CMPLX(0._RD, 0._RD, RD))
      call run_zdrot_case(u, id, 0._RD, 2._RD, CMPLX(0._RD, 0._RD, RD), CMPLX(infp, n1, RD))
      call run_zdrot_case(u, id, n1, 0._RD, CMPLX(n2, 1._RD, RD), CMPLX(n3, 1._RD, RD))
      call run_zdrot_case(u, id, 0._RD, n1, CMPLX(n2, 1._RD, RD), CMPLX(n3, 1._RD, RD))

      ! Signed zeros and unit signs
      sz = [0._RD, neg0, 1._RD, -1._RD]
      do i = 1, 4
         do j = 1, 4
            call run_zdrot_case(u, id, sz(i), sz(j), &
               CMPLX(neg0, sz(5 - i), RD), CMPLX(sz(5 - j), neg0, RD))
         end do
      end do

      rng = INT(Z'9D3F2A71C5E84B13', INT64)
      do k = 1, 100
         call run_zdrot_case(u, id, rand_mix(rng), rand_mix(rng), &
            CMPLX(rand_mix(rng), rand_mix(rng), RD), &
            CMPLX(rand_mix(rng), rand_mix(rng), RD))
      end do
   end subroutine emit_zdrot

   subroutine run_zlasr_case(u, id, code, c1, c2, s1, s2, a0)
      integer, intent(in)     :: u, code
      integer, intent(inout)  :: id
      real(RD), intent(in)    :: c1, c2, s1, s2
      complex(RD), intent(in) :: a0(3)
      real(RD)                :: cv(2), sv(2), vin(11), vout(6)
      complex(RD)             :: al(3, 1), ar(1, 3)
      character(1)            :: side, pivot, direct
      integer                 :: m, n, lda

      select case (code)
      case (0)
         side = 'L'; pivot = 'V'; direct = 'F'
      case (1)
         side = 'L'; pivot = 'V'; direct = 'B'
      case (2)
         side = 'R'; pivot = 'V'; direct = 'F'
      case (3)
         side = 'R'; pivot = 'V'; direct = 'B'
      case (4)
         side = 'L'; pivot = 'T'; direct = 'F'
      case (5)
         side = 'L'; pivot = 'T'; direct = 'B'
      case (6)
         side = 'R'; pivot = 'T'; direct = 'F'
      case (7)
         side = 'R'; pivot = 'T'; direct = 'B'
      case (8)
         side = 'L'; pivot = 'B'; direct = 'F'
      case (9)
         side = 'L'; pivot = 'B'; direct = 'B'
      case (10)
         side = 'R'; pivot = 'B'; direct = 'F'
      case default
         side = 'R'; pivot = 'B'; direct = 'B'
      end select

      cv = [c1, c2]
      sv = [s1, s2]
      if (side == 'L') then
         m = 3; n = 1; lda = 3
         al(:, 1) = a0
         call zlasr(side, pivot, direct, m, n, cv, sv, al, lda)
         vout = [REAL(al(1, 1)), AIMAG(al(1, 1)), REAL(al(2, 1)), AIMAG(al(2, 1)), &
                 REAL(al(3, 1)), AIMAG(al(3, 1))]
      else
         m = 1; n = 3; lda = 1
         ar(1, :) = a0
         call zlasr(side, pivot, direct, m, n, cv, sv, ar, lda)
         vout = [REAL(ar(1, 1)), AIMAG(ar(1, 1)), REAL(ar(1, 2)), AIMAG(ar(1, 2)), &
                 REAL(ar(1, 3)), AIMAG(ar(1, 3))]
      end if
      vin = [DBLE(code), c1, c2, s1, s2, &
             REAL(a0(1)), AIMAG(a0(1)), REAL(a0(2)), AIMAG(a0(2)), &
             REAL(a0(3)), AIMAG(a0(3))]
      id = id + 1
      call write_vec(u, 'ZLASR', id, vin, 11, vout, 6)
   end subroutine run_zlasr_case

   subroutine run_zlasr_pair(u, id, code, c1, s1, x, y)
      integer, intent(in)     :: u, code
      integer, intent(inout)  :: id
      real(RD), intent(in)    :: c1, s1
      complex(RD), intent(in) :: x, y
      complex(RD)             :: a0(3)

      a0 = (0._RD, 0._RD)
      if (code >= 8) then
         a0(3) = x
         a0(1) = y
      else
         a0(2) = x
         a0(1) = y
      end if
      call run_zlasr_case(u, id, code, c1, 1._RD, s1, 0._RD, a0)
   end subroutine run_zlasr_pair

   subroutine emit_zlasr(u)
      integer, intent(in) :: u
      real(RD)            :: neg0, infp, n1, n2, n3, n4
      complex(RD)         :: z0, a0(3)
      integer             :: id, code

      id = 0
      neg0 = nan_pay(11)
      infp = nan_pay(9)
      n1 = nan_pay(1)
      n2 = nan_pay(2)
      n3 = nan_pay(3)
      n4 = nan_pay(4)
      z0 = (0._RD, 0._RD)

      do code = 0, 11
         ! Pin all 9 ZlasrOrder booleans, product/sum ties, and drop_widen0 sites
         call run_zlasr_pair(u, id, code, n1, 0._RD, CMPLX(n2, 1._RD, RD), z0)
         call run_zlasr_pair(u, id, code, 2._RD, 0._RD, CMPLX(infp, n1, RD), z0)
         call run_zlasr_pair(u, id, code, 0._RD, n1, z0, CMPLX(n2, 1._RD, RD))
         call run_zlasr_pair(u, id, code, 0._RD, 2._RD, z0, CMPLX(infp, n1, RD))
         call run_zlasr_pair(u, id, code, n1, 0._RD, z0, CMPLX(n2, 1._RD, RD))
         call run_zlasr_pair(u, id, code, 0._RD, n1, CMPLX(n2, 1._RD, RD), z0)
         call run_zlasr_pair(u, id, code, 1._RD, 1._RD, CMPLX(n1, n3, RD), CMPLX(n2, n4, RD))
         call run_zlasr_pair(u, id, code, n1, 0._RD, CMPLX(1._RD, n2, RD), z0)
         call run_zlasr_pair(u, id, code, 0._RD, n1, z0, CMPLX(1._RD, n2, RD))
         call run_zlasr_pair(u, id, code, n1, 0._RD, z0, CMPLX(1._RD, n2, RD))
         call run_zlasr_pair(u, id, code, 0._RD, n1, CMPLX(1._RD, n2, RD), z0)
         call run_zlasr_pair(u, id, code, 2._RD, 0._RD, CMPLX(infp, 1._RD, RD), z0)
         call run_zlasr_pair(u, id, code, 0._RD, 2._RD, z0, CMPLX(infp, 1._RD, RD))
         call run_zlasr_pair(u, id, code, 2._RD, 0._RD, CMPLX(1._RD, infp, RD), z0)
         call run_zlasr_pair(u, id, code, 0._RD, 2._RD, z0, CMPLX(1._RD, infp, RD))
         ! (c=1, s=0) early skip
         a0 = [CMPLX(n1, neg0, RD), CMPLX(infp, n2, RD), CMPLX(neg0, n3, RD)]
         call run_zlasr_case(u, id, code, 1._RD, 1._RD, 0._RD, 0._RD, a0)
         ! Both rotations active
         a0 = [CMPLX(n2, 1._RD, RD), CMPLX(infp, n3, RD), CMPLX(1._RD, n4, RD)]
         call run_zlasr_case(u, id, code, 0.5_RD, n1, 0.25_RD, 0.75_RD, a0)
         a0 = [CMPLX(neg0, 0._RD, RD), CMPLX(n4, infp, RD), CMPLX(n1, neg0, RD)]
         call run_zlasr_case(u, id, code, 2._RD, -0.5_RD, n2, n3, a0)
      end do
   end subroutine emit_zlasr

   subroutine next_xorshift64(state)
      integer(INT64), intent(inout) :: state
      state = IEOR(state, ISHFT(state, 13))
      state = IEOR(state, ISHFT(state, -7))
      state = IEOR(state, ISHFT(state, 17))
   end subroutine next_xorshift64

   subroutine next_rand_idx(state, n, idx)
      integer(INT64), intent(inout) :: state
      integer, intent(in)           :: n
      integer, intent(out)          :: idx
      call next_xorshift64(state)
      idx = INT(MOD(IAND(state, INT(Z'7FFFFFFF', INT64)), INT(n, INT64))) + 1
   end subroutine next_rand_idx

   function rand_mix(state) result(x)
      integer(INT64), intent(inout) :: state
      real(RD)                      :: x
      real(RD)                      :: p(21)
      integer                       :: idx
      p(1)  = mkreal(INT(Z'7FF8000000000001', INT64))
      p(2)  = mkreal(INT(Z'FFF8000000000001', INT64))
      p(3)  = mkreal(INT(Z'7FF8000000000002', INT64))
      p(4)  = mkreal(INT(Z'FFF8000000000002', INT64))
      p(5)  = mkreal(INT(Z'7FF8000000000003', INT64))
      p(6)  = mkreal(INT(Z'FFF8000000000003', INT64))
      p(7)  = mkreal(INT(Z'7FF8000000000004', INT64))
      p(8)  = mkreal(INT(Z'FFF8000000000004', INT64))
      p(9)  = mkreal(INT(Z'7FF4000000000001', INT64))
      p(10) = mkreal(INT(Z'FFF4000000000002', INT64))
      p(11) = 0._RD
      p(12) = mkreal(INT(Z'8000000000000000', INT64))
      p(13) = mkreal(INT(Z'7FF0000000000000', INT64))
      p(14) = mkreal(INT(Z'FFF0000000000000', INT64))
      p(15) = 0.5_RD
      p(16) = -0.5_RD
      p(17) = 1._RD
      p(18) = -2._RD
      p(19) = 3._RD
      p(20) = -0.25_RD
      p(21) = 10._RD
      call next_rand_idx(state, 21, idx)
      x = p(idx)
   end function rand_mix

   function rand_sparse(state) result(x)
      ! ~70% finite / +-0, ~30% NaN / Inf so sibling terms stay unshadowed
      integer(INT64), intent(inout) :: state
      real(RD)                      :: x
      real(RD)                      :: fn(9)
      integer                       :: r, idx
      fn = [0._RD, mkreal(INT(Z'8000000000000000', INT64)), 0.5_RD, -0.5_RD, &
            1._RD, -1._RD, -2._RD, 3._RD, -0.25_RD]
      call next_rand_idx(state, 100, r)
      if (r <= 70) then
         call next_rand_idx(state, 9, idx)
         x = fn(idx)
      else
         x = rand_mix(state)
      end if
   end function rand_sparse

   subroutine pick_bdsqr_val(state, x)
      integer(INT64), intent(inout) :: state
      real(RD), intent(out)         :: x
      real(RD)                      :: p(24)
      integer                       :: idx
      p(1)  = mkreal(INT(Z'7FF8000000000001', INT64))
      p(2)  = mkreal(INT(Z'FFF8000000000001', INT64))
      p(3)  = mkreal(INT(Z'7FF8000000000002', INT64))
      p(4)  = mkreal(INT(Z'FFF8000000000002', INT64))
      p(5)  = mkreal(INT(Z'7FF8000000000003', INT64))
      p(6)  = mkreal(INT(Z'FFF8000000000003', INT64))
      p(7)  = mkreal(INT(Z'7FF8000000000004', INT64))
      p(8)  = mkreal(INT(Z'FFF8000000000004', INT64))
      p(9)  = mkreal(INT(Z'7FF4000000000001', INT64))
      p(10) = mkreal(INT(Z'FFF4000000000002', INT64))
      p(11) = 0._RD
      p(12) = mkreal(INT(Z'8000000000000000', INT64))
      p(13) = mkreal(INT(Z'7FF0000000000000', INT64))
      p(14) = mkreal(INT(Z'FFF0000000000000', INT64))
      p(15) = 0.5_RD
      p(16) = -0.5_RD
      p(17) = 1._RD
      p(18) = -2._RD
      p(19) = 3._RD
      p(20) = -0.25_RD
      p(21) = 10._RD
      p(22) = 1.E-20_RD
      p(23) = 1.E-307_RD
      p(24) = 1.E20_RD
      call next_rand_idx(state, 24, idx)
      x = p(idx)
   end subroutine pick_bdsqr_val

   function hx(x) result(h)
      real(RD), intent(in) :: x
      character(16)        :: h
      write(h, '(Z16.16)') TRANSFER(x, 0_INT64)
   end function hx

   function mkreal(bits) result(x)
      integer(INT64), intent(in) :: bits
      real(RD)                   :: x
      x = TRANSFER(bits, 0._RD)
   end function mkreal

   subroutine emit_dladiv(u)
      integer, intent(in) :: u
      real(RD)            :: vin(4), vout(2), a, b, c, d, p, q
      integer(INT64)      :: rng
      integer             :: id, k
      real(RD)            :: ex(4, 16)

      id = 0
      ex(:, 1)  = [1._RD, 2._RD, 3._RD, 4._RD]
      ex(:, 2)  = [1._RD, 2._RD, 4._RD, 3._RD]
      ex(:, 3)  = [1.E200_RD, 1.E200_RD, 1.E200_RD, 0.5E200_RD]
      ex(:, 4)  = [1.E-200_RD, 1.E-200_RD, 0.5E-200_RD, 1.E-200_RD]
      ex(:, 5)  = [1.E307_RD, -1.E307_RD, 0.5_RD, 0.25_RD]
      ex(:, 6)  = [nan_pay(11), nan_pay(11), 1._RD, nan_pay(11)]
      ex(:, 7)  = [nan_pay(1), nan_pay(2), 3._RD, 4._RD]
      ex(:, 8)  = [1._RD, 2._RD, nan_pay(3), nan_pay(4)]
      ex(:, 9)  = [nan_pay(1), 1._RD, 2._RD, nan_pay(5)]
      ex(:, 10) = [1._RD, nan_pay(2), nan_pay(6), 3._RD]
      ex(:, 11) = [nan_pay(1), nan_pay(2), nan_pay(3), nan_pay(4)]
      ex(:, 12) = [nan_pay(9), 1._RD, nan_pay(10), 2._RD]
      ex(:, 13) = [1._RD, nan_pay(9), 1.E-307_RD, 1.E307_RD]
      ex(:, 14) = [1.E307_RD, 1._RD, 1.E-307_RD, 1.E-307_RD]
      ex(:, 15) = [nan_pay(7), nan_pay(9), 1._RD, 1._RD]
      ex(:, 16) = [0._RD, 0._RD, nan_pay(1), nan_pay(2)]

      do k = 1, 16
         a = ex(1, k); b = ex(2, k); c = ex(3, k); d = ex(4, k)
         call dladiv(a, b, c, d, p, q)
         vin = [a, b, c, d]
         vout = [p, q]
         id = id + 1
         call write_vec(u, 'DLADIV', id, vin, 4, vout, 2)
      end do

      rng = INT(Z'D1AD1F0019830001', INT64)
      do k = 1, 16
         a = rand_mix(rng); b = rand_mix(rng)
         c = rand_mix(rng); d = rand_mix(rng)
         call dladiv(a, b, c, d, p, q)
         vin = [a, b, c, d]
         vout = [p, q]
         id = id + 1
         call write_vec(u, 'DLADIV', id, vin, 4, vout, 2)
      end do
      call emit_dladiv_ext(u, id)
   end subroutine emit_dladiv

   subroutine emit_zgemm(u)
      integer, intent(in) :: u
      character(1)        :: trs(3)
      integer(INT64)      :: rng
      integer             :: id, ta, tb, ivar, m, n, kk, r, c, idx
      complex(RD)         :: alpha, beta, zmA(4, 4), zmB(4, 4), zmC(3, 2)
      real(RD)            :: vin(85), vout(12)

      trs = ['N', 'T', 'C']
      rng = INT(Z'5E33000019830002', INT64)
      id = 0
      do ta = 1, 3
         do tb = 1, 3
            do ivar = 1, 4
               select case (ivar)
               case (1)
                  m = 2; n = 2; kk = 0
                  alpha = CMPLX(1._RD, 0._RD, RD)
                  beta = CMPLX(rand_mix(rng), rand_mix(rng), RD)
               case (2)
                  m = 3; n = 2; kk = 2
                  alpha = CMPLX(0._RD, 0._RD, RD)
                  beta = CMPLX(0._RD, 0._RD, RD)
               case (3)
                  m = 3; n = 2; kk = 3
                  alpha = CMPLX(1._RD, 0._RD, RD)
                  beta = CMPLX(nan_pay(11), nan_pay(1), RD)
               case default
                  m = 2; n = 2; kk = 3
                  alpha = CMPLX(rand_mix(rng), rand_mix(rng), RD)
                  beta = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
               end select

               zmA = (0._RD, 0._RD)
               zmB = (0._RD, 0._RD)
               do c = 1, 3
                  do r = 1, 3
                     zmA(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                     zmB(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end do
               end do
               do c = 1, 2
                  do r = 1, 3
                     zmC(r, c) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
                  end do
               end do

               vin(1) = DBLE(ta - 1)
               vin(2) = DBLE(tb - 1)
               vin(3) = DBLE(m)
               vin(4) = DBLE(n)
               vin(5) = DBLE(kk)
               vin(6) = REAL(alpha); vin(7) = AIMAG(alpha)
               vin(8) = REAL(beta);  vin(9) = AIMAG(beta)
               idx = 10
               do c = 1, 4
                  do r = 1, 4
                     vin(idx) = REAL(zmA(r, c)); vin(idx + 1) = AIMAG(zmA(r, c))
                     idx = idx + 2
                  end do
               end do
               do c = 1, 4
                  do r = 1, 4
                     vin(idx) = REAL(zmB(r, c)); vin(idx + 1) = AIMAG(zmB(r, c))
                     idx = idx + 2
                  end do
               end do
               do c = 1, 2
                  do r = 1, 3
                     vin(idx) = REAL(zmC(r, c)); vin(idx + 1) = AIMAG(zmC(r, c))
                     idx = idx + 2
                  end do
               end do

               call zgemm(trs(ta), trs(tb), m, n, kk, alpha, zmA, 4, zmB, 4, beta, zmC, 3)

               idx = 1
               do c = 1, 2
                  do r = 1, 3
                     vout(idx) = REAL(zmC(r, c)); vout(idx + 1) = AIMAG(zmC(r, c))
                     idx = idx + 2
                  end do
               end do
               id = id + 1
               call write_vec(u, 'ZGEMM', id, vin, 85, vout, 12)
            end do
         end do
      end do
      call emit_zgemm_ext(u, id)
   end subroutine emit_zgemm

   subroutine emit_zgemv(u)
      integer, intent(in) :: u
      character(1)        :: trs(3)
      integer(INT64)      :: rng
      integer             :: id, tr, is, iv, m, n, incx, incy, r, c, idx
      integer             :: ixs(4), iys(4)
      complex(RD)         :: alpha, beta, zmA(4, 3), vx(8), vy(8)
      real(RD)            :: vin(65), vout(16)

      trs = ['N', 'T', 'C']
      ixs = [1, 2, 1, 2]
      iys = [1, 1, 2, 2]
      rng = INT(Z'5E3F000019830003', INT64)
      id = 0
      do tr = 1, 3
         do is = 1, 4
            incx = ixs(is)
            incy = iys(is)
            do iv = 1, 2
               m = 3; n = 2
               if (iv == 1) then
                  alpha = CMPLX(1._RD, nan_pay(11), RD)
                  beta = CMPLX(0._RD, 0._RD, RD)
               else
                  alpha = CMPLX(rand_mix(rng), rand_mix(rng), RD)
                  beta = CMPLX(rand_mix(rng), rand_mix(rng), RD)
               end if
               do c = 1, 3
                  do r = 1, 4
                     zmA(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end do
               end do
               do r = 1, 8
                  vx(r) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
                  vy(r) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
               end do

               vin(1) = DBLE(tr - 1)
               vin(2) = DBLE(m)
               vin(3) = DBLE(n)
               vin(4) = DBLE(incx)
               vin(5) = DBLE(incy)
               vin(6) = REAL(alpha); vin(7) = AIMAG(alpha)
               vin(8) = REAL(beta);  vin(9) = AIMAG(beta)
               idx = 10
               do c = 1, 3
                  do r = 1, 4
                     vin(idx) = REAL(zmA(r, c)); vin(idx + 1) = AIMAG(zmA(r, c))
                     idx = idx + 2
                  end do
               end do
               do r = 1, 8
                  vin(idx) = REAL(vx(r)); vin(idx + 1) = AIMAG(vx(r))
                  idx = idx + 2
               end do
               do r = 1, 8
                  vin(idx) = REAL(vy(r)); vin(idx + 1) = AIMAG(vy(r))
                  idx = idx + 2
               end do

               call zgemv(trs(tr), m, n, alpha, zmA, 4, vx, incx, beta, vy, incy)

               idx = 1
               do r = 1, 8
                  vout(idx) = REAL(vy(r)); vout(idx + 1) = AIMAG(vy(r))
                  idx = idx + 2
               end do
               id = id + 1
               call write_vec(u, 'ZGEMV', id, vin, 65, vout, 16)
            end do
         end do
      end do
      call emit_zgemv_ext(u, id)
   end subroutine emit_zgemv

   subroutine emit_zgerc(u)
      integer, intent(in) :: u
      integer(INT64)      :: rng
      integer             :: id, is, iv, m, n, incx, incy, r, c, idx
      integer             :: ixs(4), iys(4)
      complex(RD)         :: alpha, ga(4, 3), vx(8), vy(8)
      real(RD)            :: vin(62), vout(24)

      ixs = [1, 2, 1, 2]
      iys = [1, 1, 2, 2]
      rng = INT(Z'5E5C000019830004', INT64)
      id = 0
      do is = 1, 4
         incx = ixs(is)
         incy = iys(is)
         do iv = 1, 4
            m = 3; n = 2
            select case (iv)
            case (1)
               alpha = CMPLX(0._RD, 0._RD, RD)
            case (2)
               alpha = CMPLX(1._RD, 0._RD, RD)
            case (3)
               alpha = CMPLX(nan_pay(11), nan_pay(1), RD)
            case default
               alpha = CMPLX(rand_mix(rng), rand_mix(rng), RD)
            end select
            do c = 1, 3
               do r = 1, 4
                  ga(r, c) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
               end do
            end do
            do r = 1, 8
               vx(r) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
               vy(r) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            end do

            vin(1) = DBLE(m)
            vin(2) = DBLE(n)
            vin(3) = DBLE(incx)
            vin(4) = DBLE(incy)
            vin(5) = REAL(alpha); vin(6) = AIMAG(alpha)
            idx = 7
            do c = 1, 3
               do r = 1, 4
                  vin(idx) = REAL(ga(r, c)); vin(idx + 1) = AIMAG(ga(r, c))
                  idx = idx + 2
               end do
            end do
            do r = 1, 8
               vin(idx) = REAL(vx(r)); vin(idx + 1) = AIMAG(vx(r))
               idx = idx + 2
            end do
            do r = 1, 8
               vin(idx) = REAL(vy(r)); vin(idx + 1) = AIMAG(vy(r))
               idx = idx + 2
            end do

            call zgerc(m, n, alpha, vx, incx, vy, incy, ga, 4)

            idx = 1
            do c = 1, 3
               do r = 1, 4
                  vout(idx) = REAL(ga(r, c)); vout(idx + 1) = AIMAG(ga(r, c))
                  idx = idx + 2
               end do
            end do
            id = id + 1
            call write_vec(u, 'ZGERC', id, vin, 62, vout, 24)
         end do
      end do
   end subroutine emit_zgerc

   subroutine emit_zlahqr(u)
      integer, intent(in) :: u
      integer(INT64)      :: rng
      integer             :: id, k, ilo, ihi, info, r, c, idx, submode
      logical             :: wantt, wantz
      complex(RD)         :: h5(5, 5), w5(5), z5(5, 5)
      real(RD)            :: vin(105), vout(111)

      rng = INT(Z'71A4050019830005', INT64)
      id = 0
      do k = 1, 24
         wantt = (MOD(k - 1, 2) == 0)
         wantz = (MOD((k - 1) / 2, 2) == 0)
         select case (MOD(k - 1, 3))
         case (0)
            ilo = 1; ihi = 5
         case (1)
            ilo = 2; ihi = 5
         case default
            ilo = 1; ihi = 4
         end select
         h5 = (0._RD, 0._RD)
         z5 = (0._RD, 0._RD)
         do r = 1, 5
            z5(r, r) = (1._RD, 0._RD)
         end do

         submode = MOD(k - 1, 4)
         if (submode == 0) then
            ! Cyclic shift with NaN contamination triggers exceptional shifts
            do r = 1, 4
               h5(r + 1, r) = (1._RD, 0._RD)
            end do
            h5(1, 5) = (1._RD, 0._RD)
            h5(2, 4) = CMPLX(nan_pay(1), 0._RD, RD)
            h5(1, 3) = CMPLX(nan_pay(11), nan_pay(2), RD)
         else if (submode == 1) then
            ! Zero diagonals + tiny subdiagonal + NaNs
            do c = 1, 5
               do r = 1, c
                  if (r == c) then
                     h5(r, c) = CMPLX(0._RD, nan_pay(11), RD)
                  else
                     h5(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end if
               end do
               if (c < 5) then
                  if (c == 3) then
                     h5(c + 1, c) = CMPLX(1.E-18_RD, nan_pay(1), RD)
                  else
                     h5(c + 1, c) = CMPLX(1._RD, nan_pay(11), RD)
                  end if
               end if
            end do
         else
            do c = 1, 5
               do r = 1, MIN(5, c + 1)
                  if (k > 18) then
                     h5(r, c) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
                  else
                     h5(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end if
               end do
               if (c <= 3 .and. MOD(k, 2) == 0) then
                  h5(c + 2, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
               end if
            end do
         end if
         if (wantz .and. MOD(k, 3) == 0) then
            do c = 1, 5
               do r = 1, 5
                  if (MOD(r + c, 2) == 0) then
                     z5(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end if
               end do
            end do
         end if

         vin(1) = 5._RD
         vin(2) = MERGE(1._RD, 0._RD, wantt)
         vin(3) = MERGE(1._RD, 0._RD, wantz)
         vin(4) = DBLE(ilo)
         vin(5) = DBLE(ihi)
         idx = 6
         do c = 1, 5
            do r = 1, 5
               vin(idx) = REAL(h5(r, c)); vin(idx + 1) = AIMAG(h5(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 5
            do r = 1, 5
               vin(idx) = REAL(z5(r, c)); vin(idx + 1) = AIMAG(z5(r, c))
               idx = idx + 2
            end do
         end do

         w5 = (0._RD, 0._RD)
         call zlahqr(wantt, wantz, 5, ilo, ihi, h5, 5, w5, 1, 5, z5, 5, info)

         vout(1) = DBLE(info)
         idx = 2
         do r = 1, 5
            vout(idx) = REAL(w5(r)); vout(idx + 1) = AIMAG(w5(r))
            idx = idx + 2
         end do
         do c = 1, 5
            do r = 1, 5
               vout(idx) = REAL(h5(r, c)); vout(idx + 1) = AIMAG(h5(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 5
            do r = 1, 5
               vout(idx) = REAL(z5(r, c)); vout(idx + 1) = AIMAG(z5(r, c))
               idx = idx + 2
            end do
         end do
         id = id + 1
         call write_vec(u, 'ZLAHQR', id, vin, 105, vout, 111)
      end do
      call emit_zlahqr_ext(u, id)
   end subroutine emit_zlahqr

   subroutine emit_zlaqr3(u)
      integer, intent(in) :: u
      integer(INT64)      :: rng
      integer             :: id, k, ktop, kbot, nw, ns, nd, kwtop, r, c, idx
      logical             :: wantt, wantz
      complex(RD)         :: h6(6, 6), z6(6, 6), sh6(6), v6(6, 6), t6(6, 6), &
                             wv6(6, 6), work(256)
      real(RD)            :: vin(149), vout(158)

      rng = INT(Z'71A3030019830006', INT64)
      id = 0
      do k = 1, 16
         wantt = (MOD(k - 1, 2) == 0)
         wantz = (MOD((k - 1) / 2, 2) == 0)
         if (k <= 4) then
            ! 1-by-1 windows (deflate and non-deflate)
            ktop = MERGE(1, 3, MOD(k, 2) == 1)
            kbot = MERGE(ktop, 6, k == 4)
            nw = 1
         else if (k <= 10) then
            ktop = MERGE(1, 2, MOD(k, 2) == 0)
            kbot = MERGE(6, 5, MOD(k, 3) /= 0)
            nw = MERGE(3, 4, MOD(k, 2) == 1)
         else
            ktop = 1; kbot = 6
            nw = 3 + MOD(k, 3)
         end if

         h6 = (0._RD, 0._RD)
         z6 = (0._RD, 0._RD)
         do r = 1, 6
            z6(r, r) = (1._RD, 0._RD)
         end do
         do c = 1, 6
            do r = 1, MIN(6, c + 1)
               h6(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            end do
         end do
         kwtop = kbot - MIN(nw, kbot - ktop + 1) + 1
         if (kwtop > ktop) then
            if (MOD(k, 2) == 0) then
               h6(kwtop, kwtop - 1) = CMPLX(1.E-18_RD, 0._RD, RD)
            else
               h6(kwtop, kwtop - 1) = CMPLX(nan_pay(MOD(k, 4) + 1), 0.5_RD, RD)
            end if
         end if
         if (k >= 5 .and. k <= 10) then
            do c = kwtop, kbot
               do r = c + 1, kbot
                  h6(r, c) = CMPLX(1.E-18_RD, 0._RD, RD)
               end do
               h6(c, c) = CMPLX(nan_pay(MOD(c, 5) + 1), DBLE(c), RD)
            end do
         end if
         if (wantz .and. MOD(k, 3) == 0) then
            do c = 1, 6
               do r = 1, 6
                  if (MOD(r + c, 2) == 0) then
                     z6(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end if
               end do
            end do
         end if

         vin(1) = MERGE(1._RD, 0._RD, wantt)
         vin(2) = MERGE(1._RD, 0._RD, wantz)
         vin(3) = DBLE(ktop)
         vin(4) = DBLE(kbot)
         vin(5) = DBLE(nw)
         idx = 6
         do c = 1, 6
            do r = 1, 6
               vin(idx) = REAL(h6(r, c)); vin(idx + 1) = AIMAG(h6(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 6
            do r = 1, 6
               vin(idx) = REAL(z6(r, c)); vin(idx + 1) = AIMAG(z6(r, c))
               idx = idx + 2
            end do
         end do

         sh6 = (0._RD, 0._RD); v6 = (0._RD, 0._RD); t6 = (0._RD, 0._RD)
         wv6 = (0._RD, 0._RD); work = (0._RD, 0._RD)
         ns = 0; nd = 0
         call zlaqr3(wantt, wantz, 6, ktop, kbot, nw, h6, 6, 1, 6, z6, 6, &
                     ns, nd, sh6, v6, 6, 6, t6, 6, 6, wv6, 6, work, 256)

         vout(1) = DBLE(ns)
         vout(2) = DBLE(nd)
         idx = 3
         do r = 1, 6
            vout(idx) = REAL(sh6(r)); vout(idx + 1) = AIMAG(sh6(r))
            idx = idx + 2
         end do
         do c = 1, 6
            do r = 1, 6
               vout(idx) = REAL(h6(r, c)); vout(idx + 1) = AIMAG(h6(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 6
            do r = 1, 6
               vout(idx) = REAL(z6(r, c)); vout(idx + 1) = AIMAG(z6(r, c))
               idx = idx + 2
            end do
         end do
         id = id + 1
         call write_vec(u, 'ZLAQR3', id, vin, 149, vout, 158)
      end do
      call emit_zlaqr3_ext(u, id)
   end subroutine emit_zlaqr3

   subroutine emit_zlaqr5(u)
      integer, intent(in) :: u
      integer(INT64)      :: rng
      integer             :: id, k, kacc22, ktop, kbot, nshfts, r, c, idx
      integer             :: nss(3)
      logical             :: wantt, wantz
      complex(RD)         :: s8(6), h8(8, 8), z8(8, 8), v8(3, 3), u8(12, 12), &
                             wv8(8, 12), wh8(12, 8)
      real(RD)            :: vin(274), vout(256)

      nss = [2, 4, 6]
      rng = INT(Z'71A5050019830007', INT64)
      id = 0
      do k = 1, 18
         wantt = (MOD(k - 1, 2) == 0)
         wantz = (MOD((k - 1) / 2, 2) == 0)
         kacc22 = MOD(k - 1, 3)
         if (MOD(k, 5) == 0) then
            ktop = 2; kbot = 7
         else if (MOD(k, 7) == 0) then
            ktop = 1; kbot = 7
         else
            ktop = 1; kbot = 8
         end if
         nshfts = nss(MOD(k - 1, 3) + 1)
         if (nshfts > kbot - ktop + 1) nshfts = 2

         do r = 1, 6
            s8(r) = CMPLX(rand_mix(rng), rand_mix(rng), RD)
         end do
         h8 = (0._RD, 0._RD)
         z8 = (0._RD, 0._RD)
         do r = 1, 8
            z8(r, r) = (1._RD, 0._RD)
         end do
         do c = 1, 8
            do r = 1, MIN(8, c + 1)
               h8(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
            end do
         end do
         if (k <= 6) then
            if (MOD(k, 2) == 0) then
               do r = 1, 8
                  h8(r, r) = CMPLX(0._RD, nan_pay(11), RD)
               end do
               do c = 1, 7
                  h8(c + 1, c) = CMPLX(nan_pay(MOD(c, 4) + 1), nan_pay(11), RD)
               end do
            else
               do c = 1, 7
                  h8(c + 1, c) = CMPLX(1.E-20_RD, 0._RD, RD)
               end do
            end if
         end if
         if (wantz .and. MOD(k, 3) == 0) then
            do c = 1, 8
               do r = 1, 8
                  if (MOD(r + c, 3) == 0) then
                     z8(r, c) = CMPLX(rand_sparse(rng), rand_sparse(rng), RD)
                  end if
               end do
            end do
         end if

         vin(1) = MERGE(1._RD, 0._RD, wantt)
         vin(2) = MERGE(1._RD, 0._RD, wantz)
         vin(3) = DBLE(kacc22)
         vin(4) = DBLE(ktop)
         vin(5) = DBLE(kbot)
         vin(6) = DBLE(nshfts)
         idx = 7
         do r = 1, 6
            vin(idx) = REAL(s8(r)); vin(idx + 1) = AIMAG(s8(r))
            idx = idx + 2
         end do
         do c = 1, 8
            do r = 1, 8
               vin(idx) = REAL(h8(r, c)); vin(idx + 1) = AIMAG(h8(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 8
            do r = 1, 8
               vin(idx) = REAL(z8(r, c)); vin(idx + 1) = AIMAG(z8(r, c))
               idx = idx + 2
            end do
         end do

         v8 = (0._RD, 0._RD); u8 = (0._RD, 0._RD)
         wv8 = (0._RD, 0._RD); wh8 = (0._RD, 0._RD)
         call zlaqr5(wantt, wantz, kacc22, 8, ktop, kbot, nshfts, s8, h8, 8, &
                     1, 8, z8, 8, v8, 3, u8, 12, 8, wv8, 8, 8, wh8, 12)

         idx = 1
         do c = 1, 8
            do r = 1, 8
               vout(idx) = REAL(h8(r, c)); vout(idx + 1) = AIMAG(h8(r, c))
               idx = idx + 2
            end do
         end do
         do c = 1, 8
            do r = 1, 8
               vout(idx) = REAL(z8(r, c)); vout(idx + 1) = AIMAG(z8(r, c))
               idx = idx + 2
            end do
         end do
         id = id + 1
         call write_vec(u, 'ZLAQR5', id, vin, 274, vout, 256)
      end do
      call emit_zlaqr5_ext(u, id)
   end subroutine emit_zlaqr5

   function rand_fin_g(state) result(x)
      integer(INT64), intent(inout) :: state
      real(RD) :: x
      real(RD) :: f(10)
      integer :: idx, r
      f = [1._RD, -2._RD, 0.5_RD, 0._RD, mkreal(INT(Z'8000000000000000', INT64)), &
           -3._RD, 0.25_RD, 2._RD, -1._RD, 3._RD]
      call next_rand_idx(state, 10, r)
      if (r <= 6) then
         call next_rand_idx(state, 10, idx)
         x = f(idx)
      else
         call next_rand_idx(state, 8001, idx)
         x = DBLE(idx - 4001) / 1000._RD
      end if
   end function rand_fin_g

   function rand_spec_g(state) result(x)
      integer(INT64), intent(inout) :: state
      real(RD) :: x
      real(RD) :: p(12)
      integer :: idx
      p(1)  = mkreal(INT(Z'7FF8000000000A0A', INT64))
      p(2)  = mkreal(INT(Z'FFF800000000B0B0', INT64))
      p(3)  = mkreal(INT(Z'7FF800000000C0C0', INT64))
      p(4)  = mkreal(INT(Z'FFF800000000D0D0', INT64))
      p(5)  = mkreal(INT(Z'7FF8000000000A0A', INT64))
      p(6)  = mkreal(INT(Z'FFF800000000B0B0', INT64))
      p(7)  = mkreal(INT(Z'7FF4000000000E0E', INT64))
      p(8)  = mkreal(INT(Z'FFF4000000000F0F', INT64))
      p(9)  = mkreal(INT(Z'7FF0000000000000', INT64))
      p(10) = mkreal(INT(Z'FFF0000000000000', INT64))
      p(11) = 0._RD
      p(12) = mkreal(INT(Z'8000000000000000', INT64))
      call next_rand_idx(state, 12, idx)
      x = p(idx)
   end function rand_spec_g

   function rand_spec_or_fin_g(state) result(x)
      integer(INT64), intent(inout) :: state
      real(RD) :: x
      integer :: r
      call next_rand_idx(state, 100, r)
      if (r <= 25) then
         x = rand_spec_g(state)
      else
         x = rand_fin_g(state)
      end if
   end function rand_spec_or_fin_g

   subroutine rand_spec_cplx_g(state, z)
      integer(INT64), intent(inout) :: state
      complex(RD), intent(out) :: z
      integer :: r
      call next_rand_idx(state, 10, r)
      if (r <= 4) then
         z = CMPLX(rand_spec_g(state), rand_fin_g(state), RD)
      else if (r <= 8) then
         z = CMPLX(rand_fin_g(state), rand_spec_g(state), RD)
      else
         z = CMPLX(rand_spec_g(state), rand_spec_g(state), RD)
      end if
   end subroutine rand_spec_cplx_g

   function nan_g(idx) result(x)
      integer, intent(in) :: idx
      real(RD) :: x
      select case (idx)
      case (1); x = mkreal(INT(Z'7FF8000000000A01', INT64))
      case (2); x = mkreal(INT(Z'FFF8000000000B02', INT64))
      case (3); x = mkreal(INT(Z'7FF8000000000C03', INT64))
      case (4); x = mkreal(INT(Z'FFF8000000000D04', INT64))
      case (5); x = mkreal(INT(Z'7FF8000000000E05', INT64))
      case (6); x = mkreal(INT(Z'FFF8000000000F06', INT64))
      case (7); x = mkreal(INT(Z'7FF4000000001107', INT64))
      case (8); x = mkreal(INT(Z'FFF4000000002208', INT64))
      case default; x = mkreal(INT(Z'7FF8000000003309', INT64))
      end select
   end function nan_g

   subroutine emit_dladiv_one(u, id, a, b, c, d)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      real(RD), intent(in) :: a, b, c, d
      real(RD) :: p, q, vin(4), vout(2)
      call dladiv(a, b, c, d, p, q)
      vin = [a, b, c, d]; vout = [p, q]
      id = id + 1
      call write_vec(u, 'DLADIV', id, vin, 4, vout, 2)
   end subroutine emit_dladiv_one

   subroutine emit_dladiv_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, mode
      real(RD) :: a, b, c, d
      rng = INT(Z'D1AD1F0019831001', INT64)
      do k = 1, 160
         call next_rand_idx(rng, 5, mode)
         a = rand_spec_or_fin_g(rng); b = rand_spec_or_fin_g(rng)
         c = rand_spec_or_fin_g(rng); d = rand_spec_or_fin_g(rng)
         if (mode == 1) then
            d = 0._RD
            if (MOD(k, 2) == 0) d = mkreal(INT(Z'8000000000000000', INT64))
         else if (mode == 2) then
            b = 1.E-200_RD; c = 1.E200_RD; d = 1._RD
            if (MOD(k, 2) == 0) a = rand_spec_g(rng)
         else if (mode == 3) then
            a = MERGE(1.E308_RD, rand_spec_g(rng), MOD(k, 2) == 0)
            c = MERGE(1.E308_RD, 1.E-308_RD, MOD(k, 3) == 0)
            d = MERGE(1.E308_RD, rand_fin_g(rng), MOD(k, 4) == 0)
         else if (mode == 4) then
            if (MOD(k, 2) == 0) then
               c = 1._RD; d = 4._RD
            else
               c = 4._RD; d = 1._RD
            end if
            call next_rand_idx(rng, 4, mode)
            if (mode == 1) a = rand_spec_g(rng)
            if (mode == 2) b = rand_spec_g(rng)
            if (mode == 3) c = rand_spec_g(rng)
            if (mode == 4) d = rand_spec_g(rng)
         end if
         if (.not. ANY(k == [126, 138])) cycle
         call emit_dladiv_one(u, id, a, b, c, d)
      end do
      ! Distinct NaNs pinning dladiv1:1595 and dladiv:1614 fmax(|a|,|b|)
      call emit_dladiv_one(u, id, nan_g(1), nan_g(2), nan_g(3), nan_g(4))
      call emit_dladiv_one(u, id, nan_g(1), 1.5E308_RD, 0.5_RD, 0._RD)
   end subroutine emit_dladiv_ext

   subroutine emit_zgemm_one(u, id, ta, tb, kk, alpha, beta, zmA, zmB, zmC)
      integer, intent(in) :: u, ta, tb, kk
      integer, intent(inout) :: id
      complex(RD), intent(in) :: alpha, beta, zmA(4, 4), zmB(4, 4), zmC(3, 2)
      complex(RD) :: cw(3, 2)
      character(1) :: trs(3)
      real(RD) :: vin(85), vout(12)
      integer :: r, c, pos
      trs = ['N', 'T', 'C']
      cw = zmC
      vin(1) = DBLE(ta - 1); vin(2) = DBLE(tb - 1)
      vin(3) = 3._RD; vin(4) = 2._RD; vin(5) = DBLE(kk)
      vin(6) = REAL(alpha); vin(7) = AIMAG(alpha)
      vin(8) = REAL(beta);  vin(9) = AIMAG(beta)
      pos = 10
      do c = 1, 4; do r = 1, 4
         vin(pos) = REAL(zmA(r, c)); vin(pos + 1) = AIMAG(zmA(r, c)); pos = pos + 2
      end do; end do
      do c = 1, 4; do r = 1, 4
         vin(pos) = REAL(zmB(r, c)); vin(pos + 1) = AIMAG(zmB(r, c)); pos = pos + 2
      end do; end do
      do c = 1, 2; do r = 1, 3
         vin(pos) = REAL(cw(r, c)); vin(pos + 1) = AIMAG(cw(r, c)); pos = pos + 2
      end do; end do
      call zgemm(trs(ta), trs(tb), 3, 2, kk, alpha, zmA, 4, zmB, 4, beta, cw, 3)
      pos = 1
      do c = 1, 2; do r = 1, 3
         vout(pos) = REAL(cw(r, c)); vout(pos + 1) = AIMAG(cw(r, c)); pos = pos + 2
      end do; end do
      id = id + 1
      call write_vec(u, 'ZGEMM', id, vin, 85, vout, 12)
   end subroutine emit_zgemm_one

   subroutine emit_zgemm_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, ta, tb, kk, iv, r, c, ns, idx
      integer, parameter :: KEEP(22) = [10, 22, 37, 52, 54, 78, 89, 107, 114, &
         120, 137, 142, 149, 166, 167, 172, 196, 257, 260, 263, 264, 265]
      complex(RD) :: alpha, beta, zmA(4, 4), zmB(4, 4), zmC(3, 2)
      complex(RD) :: n12, n34, n56, n78, p(4)
      real(RD) :: inf
      rng = INT(Z'5E33000019831002', INT64)
      k = 0
      do ta = 1, 3
         do tb = 1, 3
            do kk = 0, 4
               do iv = 1, 6
                  select case (iv)
                  case (1)
                     alpha = CMPLX(0._RD, 0._RD, RD)
                     beta = CMPLX(rand_spec_or_fin_g(rng), rand_spec_or_fin_g(rng), RD)
                  case (2)
                     alpha = CMPLX(1._RD, 0._RD, RD)
                     beta = CMPLX(0._RD, 0._RD, RD)
                  case (3)
                     alpha = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                     beta = CMPLX(1._RD, 0._RD, RD)
                  case (4)
                     alpha = CMPLX(rand_spec_g(rng), rand_fin_g(rng), RD)
                     beta = CMPLX(rand_fin_g(rng), rand_spec_g(rng), RD)
                  case (5)
                     alpha = CMPLX(rand_fin_g(rng), rand_spec_g(rng), RD)
                     beta = CMPLX(rand_spec_g(rng), rand_fin_g(rng), RD)
                  case default
                     alpha = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                     beta = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                  end select
                  do c = 1, 4; do r = 1, 4
                     zmA(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                     zmB(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                  end do; end do
                  do c = 1, 2; do r = 1, 3
                     zmC(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                  end do; end do
                  call next_rand_idx(rng, 4, ns)
                  do idx = 1, ns
                     call next_rand_idx(rng, 4, r); call next_rand_idx(rng, 4, c)
                     call rand_spec_cplx_g(rng, zmA(r, c))
                  end do
                  call next_rand_idx(rng, 4, ns)
                  do idx = 1, ns
                     call next_rand_idx(rng, 4, r); call next_rand_idx(rng, 4, c)
                     call rand_spec_cplx_g(rng, zmB(r, c))
                  end do
                  call next_rand_idx(rng, 2, ns)
                  do idx = 1, ns
                     call next_rand_idx(rng, 3, r); call next_rand_idx(rng, 2, c)
                     call rand_spec_cplx_g(rng, zmC(r, c))
                  end do
                  if (kk >= 2 .and. iv >= 4) then
                     call rand_spec_cplx_g(rng, zmA(1, 1))
                     call rand_spec_cplx_g(rng, zmB(1, 1))
                     if (kk >= 3) then
                        call rand_spec_cplx_g(rng, zmA(3, 1))
                        call rand_spec_cplx_g(rng, zmB(1, 3))
                     end if
                  end if
                  k = k + 1
                  if (.not. ANY(k == KEEP)) cycle
                  call emit_zgemm_one(u, id, ta, tb, kk, alpha, beta, zmA, zmB, zmC)
               end do
            end do
         end do
      end do
      ! Targeted distinct-NaN and half-NaN rows pinning all ('C','C'), ('T','C'),
      ! ('T','T'), beta, alpha, and axpy_prod operand orders.
      n12 = CMPLX(nan_g(1), nan_g(2), RD); n34 = CMPLX(nan_g(3), nan_g(4), RD)
      n56 = CMPLX(nan_g(5), nan_g(6), RD); n78 = CMPLX(nan_g(7), nan_g(8), RD)
      p(1) = CMPLX(nan_g(1), 2._RD, RD); p(2) = CMPLX(2._RD, nan_g(1), RD)
      p(3) = CMPLX(3._RD, nan_g(2), RD); p(4) = CMPLX(nan_g(2), 3._RD, RD)
      inf = mkreal(INT(Z'7FF0000000000000', INT64))

      ! T1:58 (ta=2 tb=2 kk=3 mode=4), T1:68 (ta=2 tb=3 kk=3 mode=2),
      ! T1:97 (ta=3 tb=3 kk=1 mode=1), T1:102 (ta=3 tb=3 kk=1 mode=6)
      call fill_zgemm_base(zmA, zmB, zmC, alpha, beta)
      beta = n56; zmC(1, 1) = n78
      call emit_zgemm_one(u, id, 2, 2, 3, alpha, beta, zmA, zmB, zmC)
      call fill_zgemm_base(zmA, zmB, zmC, alpha, beta)
      zmA(3, 1) = n12; zmB(1, 3) = n34; zmA(1, 3) = n56; zmB(3, 1) = n78
      call emit_zgemm_one(u, id, 2, 3, 3, alpha, beta, zmA, zmB, zmC)
      call fill_zgemm_base(zmA, zmB, zmC, alpha, beta)
      zmA(1, 1) = n12; zmB(1, 1) = n34
      call emit_zgemm_one(u, id, 3, 3, 1, alpha, beta, zmA, zmB, zmC)
      call fill_zgemm_base(zmA, zmB, zmC, alpha, beta)
      zmA(1, 1) = CMPLX(nan_g(1), 2._RD, RD); zmB(1, 1) = CMPLX(3._RD, nan_g(2), RD)
      zmA(3, 1) = CMPLX(2._RD, nan_g(3), RD); zmB(1, 3) = CMPLX(nan_g(4), 3._RD, RD)
      beta = n56; zmC(2, 1) = n78
      call emit_zgemm_one(u, id, 3, 3, 1, alpha, beta, zmA, zmB, zmC)

      ! T2:8 (ta=1 tb=1 m=7 alpha=0), T2:39 (ta=2 tb=1 m=8),
      ! T2:41 (ta=2 tb=2 m=1), T2:47 (ta=2 tb=2 m=7), T2:53 (ta=2 tb=3 m=3)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      call emit_zgemm_one(u, id, 1, 1, 3, (0._RD, 0._RD), p(2), zmA, zmB, &
         reshape([p(3), (1._RD, -0.5_RD), (1._RD, -0.5_RD), &
                  (1._RD, -0.5_RD), (1._RD, -0.5_RD), (1._RD, -0.5_RD)], [3, 2]))
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmC(1, 1) = p(4)
      call emit_zgemm_one(u, id, 2, 1, 3, (1.5_RD, -0.5_RD), p(2), zmA, zmB, zmC)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmA(1, 1) = p(2); zmB(1, 1) = p(3); zmA(3, 1) = p(2); zmB(1, 3) = p(3)
      call emit_zgemm_one(u, id, 2, 2, 3, (1.5_RD, -0.5_RD), (-0.5_RD, 1.5_RD), zmA, zmB, zmC)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmC(1, 1) = p(3)
      call emit_zgemm_one(u, id, 2, 2, 3, (1.5_RD, -0.5_RD), p(2), zmA, zmB, zmC)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmA(1, 1) = p(2); zmB(1, 1) = p(4); zmA(3, 1) = p(2); zmB(1, 3) = p(4)
      call emit_zgemm_one(u, id, 2, 3, 3, (1.5_RD, -0.5_RD), (-0.5_RD, 1.5_RD), zmA, zmB, zmC)

      ! T3:83 (ta=2 tb=3 blk=1 m=3), T3:129 (ta=3 tb=3 blk=1 m=1),
      ! T3:149 (extra1 c=2 ta=2 tb=3), T3:152 (extra2 k=2)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmA(3, 1) = p(2); zmB(1, 3) = p(4)
      call emit_zgemm_one(u, id, 2, 3, 3, (1._RD, 0._RD), (0._RD, 0._RD), zmA, zmB, zmC)
      zmA = (1._RD, 0.5_RD); zmB = (0.5_RD, -1._RD); zmC = (1._RD, -0.5_RD)
      zmA(3, 1) = p(2); zmB(1, 3) = p(3)
      call emit_zgemm_one(u, id, 3, 3, 3, (1._RD, 0._RD), (0._RD, 0._RD), zmA, zmB, zmC)
      zmA = (0._RD, 0._RD); zmB = (0._RD, 0._RD); zmC = (0._RD, 0._RD)
      zmA(1, 1) = p(2); zmB(1, 1) = p(3)
      call emit_zgemm_one(u, id, 2, 3, 1, (1._RD, 0._RD), (0._RD, 0._RD), zmA, zmB, zmC)
      zmA = (1._RD, 0._RD); zmB = (1._RD, 0._RD); zmC = (1._RD, 0._RD)
      zmC(1, 1) = p(2)
      call emit_zgemm_one(u, id, 2, 2, 1, (1._RD, 0._RD), p(4), zmA, zmB, zmC)

      ! T4:2, T4:4, T4:6, T4:7 (Inf*0 default-NaN decoupling for im*im & mul_alpha)
      zmA = (0._RD, 0._RD); zmB = (0._RD, 0._RD); zmC = (0._RD, 0._RD)
      zmA(1, 1) = CMPLX(2._RD, nan_g(2), RD); zmB(1, 1) = (1._RD, 0._RD)
      call emit_zgemm_one(u, id, 1, 1, 1, CMPLX(inf, 1._RD, RD), (0._RD, 0._RD), zmA, zmB, zmC)
      zmA(1, 1) = CMPLX(inf, 1._RD, RD); zmB(1, 1) = (1._RD, 0._RD)
      call emit_zgemm_one(u, id, 3, 2, 1, CMPLX(2._RD, nan_g(2), RD), (0._RD, 0._RD), zmA, zmB, zmC)
      call emit_zgemm_one(u, id, 2, 2, 1, CMPLX(2._RD, nan_g(1), RD), (0._RD, 0._RD), zmA, zmB, zmC)
      call emit_zgemm_one(u, id, 2, 2, 1, CMPLX(nan_g(2), 2._RD, RD), (0._RD, 0._RD), zmA, zmB, zmC)
   end subroutine emit_zgemm_ext

   subroutine fill_zgemm_base(zmA, zmB, zmC, alpha, beta)
      complex(RD), intent(out) :: zmA(4, 4), zmB(4, 4), zmC(3, 2), alpha, beta
      integer :: r, c
      do c = 1, 4; do r = 1, 4
         zmA(r, c) = CMPLX(DBLE(r) * 0.5_RD, DBLE(c) * (-0.25_RD), RD)
         zmB(r, c) = CMPLX(DBLE(c) * 0.75_RD, DBLE(r) * 0.5_RD, RD)
      end do; end do
      do c = 1, 2; do r = 1, 3
         zmC(r, c) = CMPLX(1._RD + DBLE(r) * 0.25_RD, -0.5_RD * DBLE(c), RD)
      end do; end do
      alpha = CMPLX(1.5_RD, -0.75_RD, RD)
      beta = CMPLX(-0.5_RD, 1.25_RD, RD)
   end subroutine fill_zgemm_base

   subroutine emit_zgemv_one(u, id, tr, incx, incy, alpha, beta, zmA, vx, vy)
      integer, intent(in) :: u, tr, incx, incy
      integer, intent(inout) :: id
      complex(RD), intent(in) :: alpha, beta, zmA(4, 3), vx(8), vy(8)
      complex(RD) :: yw(8)
      character(1) :: trs(3)
      real(RD) :: vin(65), vout(16)
      integer :: r, c, pos
      trs = ['N', 'T', 'C']
      yw = vy
      vin(1) = DBLE(tr - 1); vin(2) = 3._RD; vin(3) = 2._RD
      vin(4) = DBLE(incx); vin(5) = DBLE(incy)
      vin(6) = REAL(alpha); vin(7) = AIMAG(alpha)
      vin(8) = REAL(beta);  vin(9) = AIMAG(beta)
      pos = 10
      do c = 1, 3; do r = 1, 4
         vin(pos) = REAL(zmA(r, c)); vin(pos + 1) = AIMAG(zmA(r, c)); pos = pos + 2
      end do; end do
      do r = 1, 8
         vin(pos) = REAL(vx(r)); vin(pos + 1) = AIMAG(vx(r)); pos = pos + 2
      end do
      do r = 1, 8
         vin(pos) = REAL(yw(r)); vin(pos + 1) = AIMAG(yw(r)); pos = pos + 2
      end do
      call zgemv(trs(tr), 3, 2, alpha, zmA, 4, vx, incx, beta, yw, incy)
      pos = 1
      do r = 1, 8
         vout(pos) = REAL(yw(r)); vout(pos + 1) = AIMAG(yw(r)); pos = pos + 2
      end do
      id = id + 1
      call write_vec(u, 'ZGEMV', id, vin, 65, vout, 16)
   end subroutine emit_zgemv_one

   subroutine emit_zgemv_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, tr, is, iv, r, c, ns, idx, ixs(4), iys(4)
      complex(RD) :: alpha, beta, zmA(4, 3), vx(8), vy(8), p(4)
      ixs = [1, 2, 1, 2]; iys = [1, 1, 2, 2]
      rng = INT(Z'5E3F000019831003', INT64)
      k = 0
      do tr = 1, 3
         do is = 1, 4
            do iv = 1, 10
               if (iv == 1) then
                  alpha = CMPLX(0._RD, 0._RD, RD)
                  beta = CMPLX(rand_spec_or_fin_g(rng), rand_spec_or_fin_g(rng), RD)
               else if (iv == 2) then
                  alpha = CMPLX(1._RD, 0._RD, RD)
                  beta = CMPLX(0._RD, 0._RD, RD)
               else if (iv == 3) then
                  alpha = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                  beta = CMPLX(1._RD, 0._RD, RD)
               else
                  alpha = CMPLX(rand_spec_or_fin_g(rng), rand_spec_or_fin_g(rng), RD)
                  beta = CMPLX(rand_spec_or_fin_g(rng), rand_spec_or_fin_g(rng), RD)
               end if
               do c = 1, 3; do r = 1, 4
                  zmA(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               end do; end do
               do r = 1, 8
                  vx(r) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
                  vy(r) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               end do
               call next_rand_idx(rng, 3, ns)
               do idx = 1, ns
                  call next_rand_idx(rng, 4, r); call next_rand_idx(rng, 3, c)
                  call rand_spec_cplx_g(rng, zmA(r, c))
               end do
               call next_rand_idx(rng, 2, ns)
               do idx = 1, ns
                  call next_rand_idx(rng, 8, r); call rand_spec_cplx_g(rng, vx(r))
                  call next_rand_idx(rng, 8, r); call rand_spec_cplx_g(rng, vy(r))
               end do
               k = k + 1
               if (.not. ANY(k == [4, 116, 119, 120])) cycle
               call emit_zgemv_one(u, id, tr, ixs(is), iys(is), alpha, beta, zmA, vx, vy)
            end do
         end do
      end do
      ! T1:39 (tr=3, incx=2, incy=1, mode=3)
      do c = 1, 3; do r = 1, 4
         zmA(r, c) = CMPLX(0.5_RD * DBLE(r), -0.25_RD * DBLE(c), RD)
      end do; end do
      do r = 1, 8
         vx(r) = CMPLX(1._RD + 0.25_RD * DBLE(r), -0.5_RD, RD)
         vy(r) = CMPLX(-0.5_RD, 0.75_RD * DBLE(r), RD)
      end do
      zmA(2, 1) = CMPLX(nan_g(1), nan_g(2), RD)
      vx(1) = (1._RD, 2._RD); vx(2) = CMPLX(nan_g(3), nan_g(4), RD)
      vx(3) = CMPLX(nan_g(3), nan_g(4), RD)
      call emit_zgemv_one(u, id, 3, 2, 1, (1.5_RD, -0.5_RD), (-0.5_RD, 1.5_RD), zmA, vx, vy)
      ! T4:1 and T4:3 (incx=2 half-NaNs pinning zblas.rs:373 and 377)
      p(1) = CMPLX(nan_g(1), 2._RD, RD); p(2) = CMPLX(2._RD, nan_g(1), RD)
      p(3) = CMPLX(3._RD, nan_g(2), RD); p(4) = CMPLX(nan_g(2), 3._RD, RD)
      zmA = (0._RD, 0._RD); vx = (0._RD, 0._RD); vy = (0._RD, 0._RD)
      zmA(1, 1) = p(2); vx(1) = p(3)
      call emit_zgemv_one(u, id, 3, 2, 1, (1._RD, 0._RD), (0._RD, 0._RD), zmA, vx, vy)
      zmA(1, 1) = p(2); vx(1) = p(4)
      call emit_zgemv_one(u, id, 3, 2, 1, (1._RD, 0._RD), (0._RD, 0._RD), zmA, vx, vy)
   end subroutine emit_zgemv_ext

   subroutine emit_zlahqr_one(u, id, n, wt, wz, ilo, ihi, h0, z0)
      integer, intent(in) :: u, n, wt, wz, ilo, ihi
      integer, intent(inout) :: id
      complex(RD), intent(in) :: h0(6, 6), z0(6, 6)
      complex(RD) :: h(6, 6), z(6, 6), w(6)
      real(RD) :: vin(149), vout(157)
      integer :: r, c, pos, info
      h = h0; z = z0; w = (0._RD, 0._RD)
      vin(1) = DBLE(n); vin(2) = DBLE(wt); vin(3) = DBLE(wz)
      vin(4) = DBLE(ilo); vin(5) = DBLE(ihi)
      pos = 6
      do c = 1, n; do r = 1, n
         vin(pos) = REAL(h(r, c)); vin(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
      end do; end do
      do c = 1, n; do r = 1, n
         vin(pos) = REAL(z(r, c)); vin(pos + 1) = AIMAG(z(r, c)); pos = pos + 2
      end do; end do
      call zlahqr(wt == 1, wz == 1, n, ilo, ihi, h, 6, w, 1, n, z, 6, info)
      vout(1) = DBLE(info); pos = 2
      do r = 1, n
         vout(pos) = REAL(w(r)); vout(pos + 1) = AIMAG(w(r)); pos = pos + 2
      end do
      do c = 1, n; do r = 1, n
         vout(pos) = REAL(h(r, c)); vout(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
      end do; end do
      do c = 1, n; do r = 1, n
         vout(pos) = REAL(z(r, c)); vout(pos + 1) = AIMAG(z(r, c)); pos = pos + 2
      end do; end do
      id = id + 1
      call write_vec(u, 'ZLAHQR', id, vin, 5 + 4 * n * n, vout, 1 + 2 * n + 4 * n * n)
   end subroutine emit_zlahqr_one

   subroutine emit_zlahqr_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, n, wt, wz, ilo, ihi, r, c, nspec, sidx, np, zprob, tmp
      integer :: pr(42), pc(42)
      integer, parameter :: KEEP(10) = [14, 383, 446, 547, 601, 846, 970, &
         1112, 1655, 1665]
      complex(RD) :: h(6, 6), z(6, 6)
      rng = INT(Z'71A4050019831005', INT64)
      do k = 1, 2000
         call next_rand_idx(rng, 6, n)
         call next_rand_idx(rng, 2, wt); wt = wt - 1
         if (wt == 1) then
            call next_rand_idx(rng, 2, wz); wz = wz - 1
         else
            wz = 0
         end if
         ilo = 1; ihi = n
         call next_rand_idx(rng, 10, tmp)
         if (n > 2 .and. tmp <= 3) then
            call next_rand_idx(rng, n, ilo)
            call next_rand_idx(rng, n - ilo + 1, ihi)
            ihi = ilo + ihi - 1
         end if
         h = (0._RD, 0._RD); z = (0._RD, 0._RD); np = 0
         do c = 1, n
            z(c, c) = (1._RD, 0._RD)
            do r = 1, MIN(n, c + 1)
               h(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               np = np + 1; pr(np) = r; pc(np) = c
            end do
         end do
         call next_rand_idx(rng, 3, tmp)
         zprob = MERGE(0, MERGE(10, 25, tmp == 2), tmp == 1)
         do r = 2, n
            call next_rand_idx(rng, 100, tmp)
            if (tmp <= zprob) h(r, r - 1) = (0._RD, 0._RD)
         end do
         call next_rand_idx(rng, 5, tmp)
         nspec = MERGE(0, MERGE(1, MERGE(2, 3, tmp == 4), tmp <= 3), tmp == 1)
         do sidx = 1, nspec
            call next_rand_idx(rng, np, tmp)
            call rand_spec_cplx_g(rng, h(pr(tmp), pc(tmp)))
         end do
         if (.not. ANY(k == KEEP)) cycle
         call emit_zlahqr_one(u, id, n, wt, wz, ilo, ihi, h, z)
      end do
      ! T1:94 (n=6, wt=1, wz=1, ilo=2, ihi=5, finite core + H(4,6)=n12) pins zeig.rs:1091
      h = (0._RD, 0._RD); z = (0._RD, 0._RD)
      do c = 1, 6
         z(c, c) = (1._RD, 0._RD)
         do r = 1, MIN(6, c + 1)
            h(r, c) = CMPLX(0.5_RD * DBLE(MOD(r * 3 + c, 5) - 2) + 0.3_RD, &
                            0.4_RD * DBLE(MOD(r + c * 2, 5) - 2) - 0.2_RD, RD)
         end do
      end do
      h(4, 6) = CMPLX(nan_g(1), nan_g(2), RD)
      call emit_zlahqr_one(u, id, 6, 1, 1, 2, 5, h, z)
   end subroutine emit_zlahqr_ext

   subroutine emit_zlaqr3_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, ktop, kbot, nw, ns, nd, r, c, pos, nspec, sidx, tmp, np
      integer :: pr(36), pc(36), kwtop
      logical :: wantt, wantz
      complex(RD) :: h6(6, 6), z6(6, 6), sh6(6), v6(6, 6), t6(6, 6), wv6(6, 6), work(256)
      real(RD) :: vin(149), vout(158)
      rng = INT(Z'71A3030019831006', INT64)
      do k = 1, 300
         call next_rand_idx(rng, 2, tmp); wantt = (tmp == 1)
         call next_rand_idx(rng, 2, tmp); wantz = (tmp == 1)
         call next_rand_idx(rng, 3, ktop)
         call next_rand_idx(rng, 6 - ktop + 1, kbot); kbot = ktop + kbot - 1
         call next_rand_idx(rng, kbot - ktop + 1, nw)
         h6 = (0._RD, 0._RD); z6 = (0._RD, 0._RD); np = 0
         do c = 1, 6
            z6(c, c) = (1._RD, 0._RD)
            do r = 1, MIN(6, c + 1)
               h6(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               np = np + 1; pr(np) = r; pc(np) = c
            end do
         end do
         kwtop = kbot - nw + 1
         if (MOD(k, 2) == 0 .and. nw >= 2) then
            do c = kwtop, kbot; do r = c + 1, kbot
               h6(r, c) = (0._RD, 0._RD)
            end do; end do
            if (kwtop > ktop) h6(kwtop, kwtop - 1) = CMPLX(1.E-18_RD, 0._RD, RD)
            call rand_spec_cplx_g(rng, h6(kwtop, kwtop))
            call rand_spec_cplx_g(rng, h6(kbot, kbot))
            call rand_spec_cplx_g(rng, h6(kwtop, kbot))
         else
            call next_rand_idx(rng, 3, nspec)
            do sidx = 1, nspec
               call next_rand_idx(rng, np, tmp)
               call rand_spec_cplx_g(rng, h6(pr(tmp), pc(tmp)))
            end do
         end if
         if (wantz .and. MOD(k, 3) == 0) then
            call next_rand_idx(rng, 6, r); call next_rand_idx(rng, 6, c)
            call rand_spec_cplx_g(rng, z6(r, c))
         end if
         if (.not. ANY(k == [104, 199])) cycle
         vin(1) = MERGE(1._RD, 0._RD, wantt); vin(2) = MERGE(1._RD, 0._RD, wantz)
         vin(3) = DBLE(ktop); vin(4) = DBLE(kbot); vin(5) = DBLE(nw)
         pos = 6
         do c = 1, 6; do r = 1, 6
            vin(pos) = REAL(h6(r, c)); vin(pos + 1) = AIMAG(h6(r, c)); pos = pos + 2
         end do; end do
         do c = 1, 6; do r = 1, 6
            vin(pos) = REAL(z6(r, c)); vin(pos + 1) = AIMAG(z6(r, c)); pos = pos + 2
         end do; end do
         sh6 = (0._RD, 0._RD); v6 = (0._RD, 0._RD); t6 = (0._RD, 0._RD)
         wv6 = (0._RD, 0._RD); work = (0._RD, 0._RD); ns = 0; nd = 0
         call zlaqr3(wantt, wantz, 6, ktop, kbot, nw, h6, 6, 1, 6, z6, 6, &
                     ns, nd, sh6, v6, 6, 6, t6, 6, 6, wv6, 6, work, 256)
         vout(1) = DBLE(ns); vout(2) = DBLE(nd); pos = 3
         do r = 1, 6
            vout(pos) = REAL(sh6(r)); vout(pos + 1) = AIMAG(sh6(r)); pos = pos + 2
         end do
         do c = 1, 6; do r = 1, 6
            vout(pos) = REAL(h6(r, c)); vout(pos + 1) = AIMAG(h6(r, c)); pos = pos + 2
         end do; end do
         do c = 1, 6; do r = 1, 6
            vout(pos) = REAL(z6(r, c)); vout(pos + 1) = AIMAG(z6(r, c)); pos = pos + 2
         end do; end do
         id = id + 1
         call write_vec(u, 'ZLAQR3', id, vin, 149, vout, 158)
      end do
   end subroutine emit_zlaqr3_ext

   subroutine emit_zlaqr5_one(u, id, wt, wz, k22, ktop, kbot, ns, s0, h0, z0)
      integer, intent(in) :: u, wt, wz, k22, ktop, kbot, ns
      integer, intent(inout) :: id
      complex(RD), intent(in) :: s0(6), h0(8, 8), z0(8, 8)
      complex(RD) :: s(6), h(8, 8), z(8, 8), v(3, 3), uu(12, 12), wv(8, 12), wh(12, 8)
      real(RD) :: vin(274), vout(256)
      integer :: r, c, pos
      s = s0; h = h0; z = z0
      v = (0._RD, 0._RD); uu = (0._RD, 0._RD); wv = (0._RD, 0._RD); wh = (0._RD, 0._RD)
      vin(1) = DBLE(wt); vin(2) = DBLE(wz); vin(3) = DBLE(k22)
      vin(4) = DBLE(ktop); vin(5) = DBLE(kbot); vin(6) = DBLE(ns)
      pos = 7
      do r = 1, 6
         vin(pos) = REAL(s(r)); vin(pos + 1) = AIMAG(s(r)); pos = pos + 2
      end do
      do c = 1, 8; do r = 1, 8
         vin(pos) = REAL(h(r, c)); vin(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
      end do; end do
      do c = 1, 8; do r = 1, 8
         vin(pos) = REAL(z(r, c)); vin(pos + 1) = AIMAG(z(r, c)); pos = pos + 2
      end do; end do
      call zlaqr5(wt == 1, wz == 1, k22, 8, ktop, kbot, ns, s, h, 8, &
                  1, 8, z, 8, v, 3, uu, 12, 8, wv, 8, 8, wh, 12)
      pos = 1
      do c = 1, 8; do r = 1, 8
         vout(pos) = REAL(h(r, c)); vout(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
      end do; end do
      do c = 1, 8; do r = 1, 8
         vout(pos) = REAL(z(r, c)); vout(pos + 1) = AIMAG(z(r, c)); pos = pos + 2
      end do; end do
      id = id + 1
      call write_vec(u, 'ZLAQR5', id, vin, 274, vout, 256)
   end subroutine emit_zlaqr5_one

   subroutine emit_zlaqr5_ext(u, id)
      integer, intent(in) :: u
      integer, intent(inout) :: id
      integer(INT64) :: rng
      integer :: k, kacc22, ktop, kbot, nshfts, r, c, nss(3), np, nspec, sidx, tmp
      integer :: pr(64), pc(64)
      integer, parameter :: KEEP(7) = [132, 212, 231, 308, 312, 347, 400]
      logical :: wantt, wantz
      complex(RD) :: s8(6), h8(8, 8), z8(8, 8)
      nss = [2, 4, 6]
      rng = INT(Z'71A5050019831007', INT64)
      do k = 1, 400
         call next_rand_idx(rng, 2, tmp); wantt = (tmp == 1)
         call next_rand_idx(rng, 2, tmp); wantz = (tmp == 1)
         call next_rand_idx(rng, 3, kacc22); kacc22 = kacc22 - 1
         call next_rand_idx(rng, 4, tmp)
         select case (tmp)
         case (1); ktop = 1; kbot = 8
         case (2); ktop = 2; kbot = 8
         case (3); ktop = 1; kbot = 7
         case default; ktop = 2; kbot = 7
         end select
         call next_rand_idx(rng, 3, tmp); nshfts = nss(tmp)
         if (nshfts > kbot - ktop + 1) nshfts = 2
         do r = 1, 6
            s8(r) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
         end do
         h8 = (0._RD, 0._RD); z8 = (0._RD, 0._RD); np = 0
         do c = 1, 8
            z8(c, c) = (1._RD, 0._RD)
            do r = 1, MIN(8, c + 1)
               h8(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               np = np + 1; pr(np) = r; pc(np) = c
            end do
         end do
         if (MOD(k, 5) == 0) then
            do c = ktop, kbot - 1
               if (MOD(c, 2) == 0) h8(c + 1, c) = CMPLX(1.E-20_RD, 0._RD, RD)
            end do
            if (MOD(k, 10) == 0) then
               h8(ktop + 1, ktop + 1) = (0._RD, 0._RD)
               h8(ktop + 2, ktop + 2) = (0._RD, 0._RD)
               h8(ktop + 2, ktop + 1) = (0._RD, 0._RD)
            end if
         end if
         call next_rand_idx(rng, 4, nspec)
         do sidx = 1, nspec
            call next_rand_idx(rng, 3, tmp)
            if (tmp == 1) then
               call next_rand_idx(rng, nshfts, r)
               call rand_spec_cplx_g(rng, s8(r))
            else
               call next_rand_idx(rng, np, r)
               call rand_spec_cplx_g(rng, h8(pr(r), pc(r)))
            end if
         end do
         if (wantz .and. MOD(k, 3) == 0) then
            call next_rand_idx(rng, 8, r); call next_rand_idx(rng, 8, c)
            call rand_spec_cplx_g(rng, z8(r, c))
         end if
         if (.not. ANY(k == KEEP)) cycle
         call emit_zlaqr5_one(u, id, MERGE(1, 0, wantt), MERGE(1, 0, wantz), &
                              kacc22, ktop, kbot, nshfts, s8, h8, z8)
      end do
      ! T1:7 (k22=0, ns=2, ktop=2, kbot=7, Z distinct NaNs) pins zeig.rs:4431
      h8 = (0._RD, 0._RD); z8 = (0._RD, 0._RD)
      do c = 1, 8
         z8(c, c) = (1._RD, 0._RD)
         do r = 1, MIN(8, c + 1)
            h8(r, c) = CMPLX(0.4_RD * DBLE(MOD(r * 3 + c, 7) - 3) + 0.35_RD, &
                             0.3_RD * DBLE(MOD(r + c * 2, 7) - 3) - 0.25_RD, RD)
         end do
      end do
      do r = 1, 6
         s8(r) = CMPLX(0.5_RD * DBLE(r) - 1.25_RD, &
                       0.35_RD * DBLE(MOD(r, 3) - 1) + 0.4_RD, RD)
      end do
      z8(2, 3) = CMPLX(nan_g(1), nan_g(2), RD)
      z8(4, 5) = CMPLX(nan_g(3), nan_g(4), RD)
      call emit_zlaqr5_one(u, id, 1, 1, 0, 2, 7, 2, s8, h8, z8)
   end subroutine emit_zlaqr5_ext

   subroutine emit_zlaqr0g(u)
      integer, intent(in) :: u
      integer(INT64) :: rng
      integer :: id, k, r, c, pos, np, nspec, sidx, tmp, zprob, info, lwk
      integer :: pr(151), pc(151)
      complex(RD) :: h(16, 16), w(16), zdum(1), work(256)
      real(RD) :: vin(303), vout(545)
      rng = INT(Z'71A0600019831008', INT64)
      id = 0
      do k = 1, 1000
         h = (0._RD, 0._RD); np = 0
         do c = 1, 16
            do r = 1, MIN(16, c + 1)
               h(r, c) = CMPLX(rand_fin_g(rng), rand_fin_g(rng), RD)
               np = np + 1; pr(np) = r; pc(np) = c
            end do
         end do
         call next_rand_idx(rng, 3, tmp)
         zprob = MERGE(0, MERGE(5, 15, tmp == 2), tmp == 1)
         do r = 2, 16
            call next_rand_idx(rng, 100, tmp)
            if (tmp <= zprob) h(r, r - 1) = (0._RD, 0._RD)
         end do
         call next_rand_idx(rng, 4, tmp)
         nspec = MERGE(1, MERGE(2, 3, tmp == 4), tmp <= 2)
         do sidx = 1, nspec
            call next_rand_idx(rng, np, tmp)
            call rand_spec_cplx_g(rng, h(pr(tmp), pc(tmp)))
         end do
         if (.not. ANY(k == [4, 12, 620, 633])) cycle
         vin(1) = 1._RD
         pos = 2
         do c = 1, 16
            do r = 1, MIN(16, c + 1)
               vin(pos) = REAL(h(r, c)); vin(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
            end do
         end do
         w = (0._RD, 0._RD); zdum = (0._RD, 0._RD); work = (0._RD, 0._RD); lwk = 256
         call zlaqr0(.true., .false., 16, 1, 16, h, 16, w, 1, 1, zdum, 1, work, lwk, info)
         vout(1) = DBLE(info)
         pos = 2
         do r = 1, 16
            vout(pos) = REAL(w(r)); vout(pos + 1) = AIMAG(w(r)); pos = pos + 2
         end do
         do c = 1, 16
            do r = 1, 16
               vout(pos) = REAL(h(r, c)); vout(pos + 1) = AIMAG(h(r, c)); pos = pos + 2
            end do
         end do
         id = id + 1
         call write_vec(u, 'ZLAQR0G', id, vin, 303, vout, 545)
      end do
   end subroutine emit_zlaqr0g

   ! ---- #1988: ZGEEV with Inf inputs and the routines it routes ----

   function rand_fin_1988(state) result(x)
      ! Finite and signed-zero values only (no NaN, no Inf).
      integer(INT64), intent(inout) :: state
      real(RD)                      :: x
      real(RD)                      :: f(12)
      integer                       :: idx
      f = [0._RD, mkreal(INT(Z'8000000000000000', INT64)), 0.5_RD, -0.5_RD, &
           1._RD, -1._RD, -2._RD, 3._RD, -0.25_RD, 1.5_RD, 2.75_RD, -3.125_RD]
      call next_rand_idx(state, 12, idx)
      x = f(idx)
   end function rand_fin_1988

   function rand_big_1988(state) result(x)
      ! rand_mix with huge and tiny finite magnitudes added (ZLATRS scaling).
      integer(INT64), intent(inout) :: state
      real(RD)                      :: x
      integer                       :: r
      call next_rand_idx(state, 100, r)
      if (r <= 15) then
         x = 1.E300_RD
      else if (r <= 25) then
         x = -1.E300_RD
      else if (r <= 30) then
         x = 1.E-300_RD
      else
         x = rand_sparse(state)
      end if
   end function rand_big_1988

   subroutine emit_zdscal(u)
      integer, intent(in) :: u
      real(RD)            :: da(5), vin(3), vout(4)
      complex(RD)         :: xu(1), xg(2), x0(6)
      integer(INT64)      :: rng
      integer             :: id, i, j, k

      id = 0
      da = [nan_g(1), nan_pay(9), 0._RD, nan_pay(11), 2._RD]
      x0 = [CMPLX(nan_g(2), nan_g(3), RD), CMPLX(nan_g(2), 1._RD, RD), &
            CMPLX(1._RD, nan_g(2), RD), CMPLX(nan_pay(9), 1._RD, RD), &
            CMPLX(1._RD, nan_pay(10), RD), CMPLX(0._RD, nan_pay(11), RD)]
      rng = INT(Z'5C2E9A13D7F0B461', INT64)
      do k = 1, 90
         if (k <= 30) then
            i = (k - 1) / 6 + 1
            j = MOD(k - 1, 6) + 1
            vin = [da(i), REAL(x0(j)), AIMAG(x0(j))]
         else
            vin = [rand_mix(rng), rand_mix(rng), rand_mix(rng)]
         end if
         xu(1) = CMPLX(vin(2), vin(3), RD)
         call zdscal(1, vin(1), xu, 1)
         xg(1) = CMPLX(vin(2), vin(3), RD)
         xg(2) = (0._RD, 0._RD)
         call zdscal(1, vin(1), xg, 2)
         vout = [REAL(xu(1)), AIMAG(xu(1)), REAL(xg(1)), AIMAG(xg(1))]
         id = id + 1
         call write_vec(u, 'ZDSCAL', id, vin, 3, vout, 4)
      end do
   end subroutine emit_zdscal

   subroutine emit_zdot(u, sect)
      ! Unit stride (incx = incy = 1) and general stride (incx = 2).
      integer, intent(in)      :: u
      character(*), intent(in) :: sect
      real(RD)                 :: vin(8), vout(4)
      complex(RD)              :: x(2), y(2), xg(3), ru, rg
      complex(RD), external    :: zdotc, zdotu
      integer(INT64)           :: rng
      integer                  :: id, k, p, q

      id = 0
      rng = INT(Z'2F81C6B0E93D5A77', INT64)
      if (sect == 'ZDOTU') rng = INT(Z'61D3A90B4C7E2F15', INT64)
      do k = 1, 154
         if (k <= 64) then
            ! One NaN and one Inf over all position pairs, finite elsewhere
            p = (k - 1) / 8 + 1
            q = MOD(k - 1, 8) + 1
            vin = [1.5_RD, -0.5_RD, 2._RD, 0.25_RD, -1._RD, 3._RD, 0.5_RD, -2._RD]
            vin(q) = nan_pay(9)
            vin(p) = nan_g(p)
            if (p == q) vin(p) = 0._RD
         else if (k <= 73) then
            ! All-distinct NaN payloads, with one position zeroed
            vin = [(nan_g(p), p = 1, 8)]
            if (k <= 72) vin(k - 64) = 0._RD
         else
            do p = 1, 8
               vin(p) = rand_sparse(rng)
            end do
         end if
         x = [CMPLX(vin(1), vin(2), RD), CMPLX(vin(3), vin(4), RD)]
         y = [CMPLX(vin(5), vin(6), RD), CMPLX(vin(7), vin(8), RD)]
         xg = [x(1), (0._RD, 0._RD), x(2)]
         if (sect == 'ZDOTC') then
            ru = zdotc(2, x, 1, y, 1)
            rg = zdotc(2, xg, 2, y, 1)
         else
            ru = zdotu(2, x, 1, y, 1)
            rg = zdotu(2, xg, 2, y, 1)
         end if
         vout = [REAL(ru), AIMAG(ru), REAL(rg), AIMAG(rg)]
         id = id + 1
         call write_vec(u, sect, id, vin, 8, vout, 4)
      end do
   end subroutine emit_zdot

   subroutine emit_zaxpy(u)
      integer, intent(in) :: u
      real(RD)            :: vin(10), vout(8)
      complex(RD)         :: za, x(2), xg(3), yu(2), yg(2)
      integer(INT64)      :: rng
      integer             :: id, k, p, q

      id = 0
      rng = INT(Z'7A0F3E5C19B2D648', INT64)
      do k = 1, 180
         if (k <= 100) then
            p = (k - 1) / 10 + 1
            q = MOD(k - 1, 10) + 1
            vin = [1.5_RD, -0.5_RD, 2._RD, 0.25_RD, -1._RD, 3._RD, 0.5_RD, -2._RD, &
                   -0.25_RD, 1._RD]
            vin(q) = nan_pay(9)
            vin(p) = nan_g(MOD(p - 1, 8) + 1)
            if (p == q) vin(p) = 0._RD
         else
            do p = 1, 10
               vin(p) = rand_sparse(rng)
            end do
         end if
         za = CMPLX(vin(1), vin(2), RD)
         x = [CMPLX(vin(3), vin(4), RD), CMPLX(vin(5), vin(6), RD)]
         yu = [CMPLX(vin(7), vin(8), RD), CMPLX(vin(9), vin(10), RD)]
         yg = yu
         xg = [x(1), (0._RD, 0._RD), x(2)]
         call zaxpy(2, za, x, 1, yu, 1)
         call zaxpy(2, za, xg, 2, yg, 1)
         vout = [REAL(yu(1)), AIMAG(yu(1)), REAL(yu(2)), AIMAG(yu(2)), &
                 REAL(yg(1)), AIMAG(yg(1)), REAL(yg(2)), AIMAG(yg(2))]
         id = id + 1
         call write_vec(u, 'ZAXPY', id, vin, 10, vout, 8)
      end do
   end subroutine emit_zaxpy

   subroutine tri_opts(code, uplo, trans, diag)
      integer, intent(in)    :: code
      character, intent(out) :: uplo, trans, diag
      uplo = MERGE('U', 'L', code / 6 == 0)
      trans = 'NTC'(MOD(code / 2, 3) + 1:MOD(code / 2, 3) + 1)
      diag = MERGE('N', 'U', MOD(code, 2) == 0)
   end subroutine tri_opts

   subroutine emit_ztrsv(u)
      ! Codes 0..11: uplo (U, L) x trans (N, T, C) x diag (N, U), 3x3.
      integer, intent(in) :: u
      real(RD)            :: vin(25), vout(12)
      complex(RD)         :: a(3, 3), xu(3), xg(6)
      character           :: uplo, trans, diag
      integer(INT64)      :: rng
      integer             :: id, code, k, p

      id = 0
      rng = INT(Z'0D9E4B7A3C2F1865', INT64)
      do code = 0, 11
         do k = 1, 32
            vin(1) = DBLE(code)
            do p = 2, 25
               vin(p) = rand_sparse(rng)
            end do
            ! Alternate which part of each diagonal entry dominates, so both
            ! Smith branches (|re| < |im| and |re| >= |im|) are taken.
            if (MOD(k, 2) == 0) then
               vin(2:3) = [0.5_RD, -2._RD]; vin(10:11) = [0.25_RD, 1.5_RD]
               vin(18:19) = [-0.5_RD, 3._RD]
            end if
            call tri_opts(code, uplo, trans, diag)
            do p = 1, 9
               a(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(2*p), vin(2*p + 1), RD)
            end do
            do p = 1, 3
               xu(p) = CMPLX(vin(18 + 2*p), vin(19 + 2*p), RD)
            end do
            xg = (0._RD, 0._RD)
            xg(1) = xu(1); xg(3) = xu(2); xg(5) = xu(3)
            call ztrsv(uplo, trans, diag, 3, a, 3, xu, 1)
            call ztrsv(uplo, trans, diag, 3, a, 3, xg, 2)
            do p = 1, 3
               vout(2*p - 1) = REAL(xu(p)); vout(2*p) = AIMAG(xu(p))
               vout(5 + 2*p) = REAL(xg(2*p - 1)); vout(6 + 2*p) = AIMAG(xg(2*p - 1))
            end do
            id = id + 1
            call write_vec(u, 'ZTRSV', id, vin, 25, vout, 12)
         end do
      end do
   end subroutine emit_ztrsv

   subroutine emit_zlatrs(u)
      ! Codes 0..11 as in ZTRSV, NORMIN = 'N'; huge entries force TSCAL < 1 and
      ! the scaled sums (zlatrs.f, USCAL /= 1).
      integer, intent(in) :: u
      real(RD)            :: vin(25), vout(10), scale, cnorm(3)
      complex(RD)         :: a(3, 3), x(3)
      character           :: uplo, trans, diag
      integer(INT64)      :: rng
      integer             :: id, code, k, p, info

      id = 0
      rng = INT(Z'3B6D0F82A51C9E47', INT64)
      do code = 0, 11
         do k = 1, 24
            vin(1) = DBLE(code)
            do p = 2, 25
               vin(p) = rand_big_1988(rng)
            end do
            call tri_opts(code, uplo, trans, diag)
            do p = 1, 9
               a(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(2*p), vin(2*p + 1), RD)
            end do
            do p = 1, 3
               x(p) = CMPLX(vin(18 + 2*p), vin(19 + 2*p), RD)
            end do
            call zlatrs(uplo, trans, diag, 'N', 3, a, 3, x, scale, cnorm, info)
            vout(1) = scale
            do p = 1, 3
               vout(2*p) = REAL(x(p)); vout(2*p + 1) = AIMAG(x(p))
            end do
            vout(8:10) = cnorm
            id = id + 1
            call write_vec(u, 'ZLATRS', id, vin, 25, vout, 10)
         end do
      end do
   end subroutine emit_zlatrs

   subroutine emit_zgebak(u)
      ! JOB = 'B', ILO = 1, IHI = 3: SIDE = 'R' scales by SCALE(i), SIDE = 'L'
      ! by 1/SCALE(i).
      integer, intent(in) :: u
      real(RD)            :: vin(24), vout(18), sc(3)
      complex(RD)         :: v(3, 3)
      integer(INT64)      :: rng
      integer             :: id, k, p, side, info

      id = 0
      rng = INT(Z'48C1E07B9A3F2D56', INT64)
      do side = 0, 1
         do k = 1, 60
            vin(1:3) = [DBLE(side), 1._RD, 3._RD]
            do p = 4, 24
               vin(p) = rand_mix(rng)
            end do
            sc = vin(4:6)
            do p = 1, 9
               v(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(5 + 2*p), vin(6 + 2*p), RD)
            end do
            call zgebak('B', MERGE('L', 'R', side == 0), 3, 1, 3, sc, 3, v, 3, info)
            do p = 1, 9
               vout(2*p - 1) = REAL(v(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
               vout(2*p) = AIMAG(v(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
            end do
            id = id + 1
            call write_vec(u, 'ZGEBAK', id, vin, 24, vout, 18)
         end do
      end do
   end subroutine emit_zgebak

   subroutine emit_ztrevc3(u)
      ! SIDE (L, R, B) x HOWMNY (A, B) x LWORK (6: NB = 1, 51: blocked NB = 8),
      ! n = 3. T (upper triangular) and Q carry NaN and Inf; the left vectors
      ! go through the conjugate-transposed ZLATRS path.
      integer, intent(in) :: u
      real(RD)            :: vin(39), vout(36), rw(3)
      complex(RD)         :: t(3, 3), q(3, 3), vl(3, 3), vr(3, 3), wk(51)
      logical             :: sel(3)
      character           :: side
      integer(INT64)      :: rng
      integer             :: id, k, p, s, hw, blk, info, m, nout, lw

      id = 0
      rng = INT(Z'1E7B4C9F02A6D38B', INT64)
      sel = .false.
      do s = 0, 2
         do hw = 0, 1
            do blk = 0, 1
               do k = 1, 10
                  vin(1:3) = [DBLE(s), DBLE(hw), DBLE(blk)]
                  do p = 1, 9
                     if (MOD(p - 1, 3) <= (p - 1) / 3) then
                        vin(2 + 2*p) = rand_spec_or_fin_g(rng)
                        vin(3 + 2*p) = rand_spec_or_fin_g(rng)
                     else
                        vin(2 + 2*p) = 0._RD
                        vin(3 + 2*p) = 0._RD
                     end if
                     t(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(2 + 2*p), vin(3 + 2*p), RD)
                  end do
                  do p = 1, 9
                     vin(20 + 2*p) = rand_spec_or_fin_g(rng)
                     vin(21 + 2*p) = rand_spec_or_fin_g(rng)
                     q(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(20 + 2*p), vin(21 + 2*p), RD)
                  end do
                  vl = q
                  vr = q
                  side = 'LRB'(s + 1:s + 1)
                  lw = MERGE(6, 51, blk == 0)
                  call ztrevc3(side, MERGE('A', 'B', hw == 0), sel, 3, t, 3, vl, 3, vr, 3, &
                     3, m, wk, lw, rw, 3, info)
                  nout = 0
                  if (s /= 1) then
                     do p = 1, 9
                        vout(nout + 1) = REAL(vl(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                        vout(nout + 2) = AIMAG(vl(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                        nout = nout + 2
                     end do
                  end if
                  if (s /= 0) then
                     do p = 1, 9
                        vout(nout + 1) = REAL(vr(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                        vout(nout + 2) = AIMAG(vr(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                        nout = nout + 2
                     end do
                  end if
                  id = id + 1
                  call write_vec(u, 'ZTREVC3', id, vin, 39, vout, nout)
               end do
            end do
         end do
      end do

      ! SMIN = MAX(CABS1(T(KI,KI))*ULP, SMLNUM) with a NaN T(KI,KI) next to a
      ! zero diagonal entry that the SMIN fix-up would replace: T(3,3) = NaN,
      ! T(1,1) = 0 (right vectors) and T(1,1) = NaN, T(3,3) = 0 (left vectors).
      do s = 0, 2
         do blk = 0, 1
            do k = 1, 2
               vin(1:3) = [DBLE(s), 0._RD, DBLE(blk)]
               vin(4:21) = 0._RD
               vin(4:5) = [0.5_RD, -1._RD]             ! T(1,1)
               vin(10:11) = [1._RD, 2._RD]             ! T(1,2)
               vin(12:13) = [-1.5_RD, 0.25_RD]         ! T(2,2)
               vin(16:17) = [3._RD, -0.5_RD]           ! T(1,3)
               vin(18:19) = [0.75_RD, 1._RD]           ! T(2,3)
               vin(20:21) = [-2._RD, 0.5_RD]           ! T(3,3)
               if (k == 1) then
                  vin(20:21) = [nan_g(1), 1._RD]
                  vin(4:5) = 0._RD
               else
                  vin(4:5) = [nan_g(3), -1._RD]
                  vin(20:21) = 0._RD
               end if
               vin(22:39) = 0._RD
               vin(22) = 1._RD; vin(30) = 1._RD; vin(38) = 1._RD
               do p = 1, 9
                  t(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(2 + 2*p), vin(3 + 2*p), RD)
                  q(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1) = CMPLX(vin(20 + 2*p), vin(21 + 2*p), RD)
               end do
               vl = q
               vr = q
               side = 'LRB'(s + 1:s + 1)
               lw = MERGE(6, 51, blk == 0)
               call ztrevc3(side, 'A', sel, 3, t, 3, vl, 3, vr, 3, 3, m, wk, lw, rw, 3, info)
               nout = 0
               if (s /= 1) then
                  do p = 1, 9
                     vout(nout + 1) = REAL(vl(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                     vout(nout + 2) = AIMAG(vl(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                     nout = nout + 2
                  end do
               end if
               if (s /= 0) then
                  do p = 1, 9
                     vout(nout + 1) = REAL(vr(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                     vout(nout + 2) = AIMAG(vr(MOD(p - 1, 3) + 1, (p - 1) / 3 + 1))
                     nout = nout + 2
                  end do
               end if
               id = id + 1
               call write_vec(u, 'ZTREVC3', id, vin, 39, vout, nout)
            end do
         end do
      end do
   end subroutine emit_ztrevc3

   subroutine run_zgeev_case(u, id, n, vin)
      ! JOBVL = JOBVR = 'V', LDA = N, LWORK = 2N (the GYRE magnus.rs call).
      ! The SDK XERBLA returns here, and SDK ZGEEV then carries on with ILO and
      ! IHI undefined, which corrupts memory. So the prefix of ZGEEV
      ! (zgeev.f: ZLANGE, the ZLASCL scaling, ZGEBAL) is first replayed on a
      ! copy with the same SDK routines, and ZGEEV itself is called only when
      ! that prefix raises no argument error. A row whose prefix does raise one
      ! (ZGEBAL argument 3: a NaN after scaling an infinite norm) records the
      ! argument number alone.
      integer, intent(in)    :: u, n
      integer, intent(inout) :: id
      real(RD), intent(in)   :: vin(:)
      real(RD)               :: vout(111), rw(2*n), rdum(1), anrm, eps, smlnum, &
                                bignum, cscale
      complex(RD)            :: a(n, n), ac(n, n), w(n), vl(n, n), vr(n, n), wk(2*n)
      integer                :: p, info, nout, ilo, ihi, ierr
      real(RD), external     :: zlange, dlamch

      do p = 1, n*n
         a(MOD(p - 1, n) + 1, (p - 1) / n + 1) = CMPLX(vin(2*p), vin(2*p + 1), RD)
      end do
      ac = a
      eps = dlamch('P')
      smlnum = dlamch('S')
      bignum = 1._RD / smlnum
      smlnum = SQRT(smlnum) / eps
      bignum = 1._RD / smlnum
      anrm = zlange('M', n, n, ac, n, rdum)
      cscale = 0._RD
      if (anrm > 0._RD .and. anrm < smlnum) then
         cscale = smlnum
      else if (anrm > bignum) then
         cscale = bignum
      end if
      xerbla_info = 0
      xerbla_allowed = .true.
      if (cscale /= 0._RD) call zlascl('G', 0, 0, anrm, cscale, n, n, ac, n, ierr)
      call zgebal('B', n, ac, n, ilo, ihi, rw, ierr)
      xerbla_allowed = .false.
      if (xerbla_info /= 0) then
         vout(1) = DBLE(xerbla_info)
         nout = 1
      else
         call zgeev('V', 'V', n, a, n, w, vl, n, vr, n, wk, 2*n, rw, info)
         vout(1) = DBLE(info)
         nout = 1
         do p = 1, n
            vout(nout + 1) = REAL(w(p)); vout(nout + 2) = AIMAG(w(p)); nout = nout + 2
         end do
         do p = 1, n*n
            vout(nout + 1) = REAL(vl(MOD(p - 1, n) + 1, (p - 1) / n + 1))
            vout(nout + 2) = AIMAG(vl(MOD(p - 1, n) + 1, (p - 1) / n + 1))
            nout = nout + 2
         end do
         do p = 1, n*n
            vout(nout + 1) = REAL(vr(MOD(p - 1, n) + 1, (p - 1) / n + 1))
            vout(nout + 2) = AIMAG(vr(MOD(p - 1, n) + 1, (p - 1) / n + 1))
            nout = nout + 2
         end do
      end if
      id = id + 1
      call write_vec(u, 'ZGEEV', id, vin, 1 + 2*n*n, vout, nout)
   end subroutine run_zgeev_case

   subroutine emit_zgeev(u)
      ! Finite matrices with one to three +-Inf entries, n = 2..5, plus the
      ! #1987 review reproducer (#1988, its row 7001).
      integer, intent(in) :: u
      real(RD)            :: vin(51)
      integer(INT64)      :: rng, bits(51)
      integer             :: id, k, n, p, ninf, pos

      id = 0
      bits = [INT(Z'4014000000000000', INT64), INT(Z'8000000000000000', INT64), &
         INT(Z'3FF0000000000000', INT64), INT(Z'3FC353F7CED91687', INT64), &
         INT(Z'400D126E978D4FDF', INT64), INT(Z'BFD10624DD2F1AA0', INT64), &
         INT(Z'0000000000000000', INT64), INT(Z'4008000000000000', INT64), &
         INT(Z'3FD0000000000000', INT64), INT(Z'0000000000000000', INT64), &
         INT(Z'4000000000000000', INT64), INT(Z'C000000000000000', INT64), &
         INT(Z'3FD0000000000000', INT64), INT(Z'8000000000000000', INT64), &
         INT(Z'BFFEFDF3B645A1CB', INT64), INT(Z'8000000000000000', INT64), &
         INT(Z'3FE3E76C8B439581', INT64), INT(Z'3FC0624DD2F1A9FC', INT64), &
         INT(Z'C008000000000000', INT64), INT(Z'BF9374BC6A7EF9DB', INT64), &
         INT(Z'3FE0000000000000', INT64), INT(Z'BFE4E5604189374C', INT64), &
         INT(Z'40055C28F5C28F5C', INT64), INT(Z'400199999999999A', INT64), &
         INT(Z'4000000000000000', INT64), INT(Z'0000000000000000', INT64), &
         INT(Z'0000000000000000', INT64), INT(Z'3FF649BA5E353F7D', INT64), &
         INT(Z'3FDB333333333333', INT64), INT(Z'0000000000000000', INT64), &
         INT(Z'FFF0000000000000', INT64), INT(Z'3FFF74BC6A7EF9DB', INT64), &
         INT(Z'3FF8D4FDF3B645A2', INT64), INT(Z'40039374BC6A7EFA', INT64), &
         INT(Z'BFFCA3D70A3D70A4', INT64), INT(Z'0000000000000000', INT64), &
         INT(Z'C000000000000000', INT64), INT(Z'BFF0000000000000', INT64), &
         INT(Z'C00D74BC6A7EF9DB', INT64), INT(Z'BFF0000000000000', INT64), &
         INT(Z'C00A5810624DD2F2', INT64), INT(Z'3FE0000000000000', INT64), &
         INT(Z'3FD0000000000000', INT64), INT(Z'3FE0000000000000', INT64), &
         INT(Z'4008000000000000', INT64), INT(Z'400DFBE76C8B4396', INT64), &
         INT(Z'40099DB22D0E5604', INT64), INT(Z'4008000000000000', INT64), &
         INT(Z'3FF1AE147AE147AE', INT64), INT(Z'C000000000000000', INT64), &
         INT(Z'C000000000000000', INT64)]
      do p = 1, 51
         vin(p) = mkreal(bits(p))
      end do
      call run_zgeev_case(u, id, 5, vin)

      rng = INT(Z'6A1F0C3D8E52B947', INT64)
      do k = 1, 160
         n = MOD(k - 1, 4) + 2
         vin(1) = DBLE(n)
         do p = 2, 1 + 2*n*n
            vin(p) = rand_fin_1988(rng)
         end do
         call next_rand_idx(rng, 3, ninf)
         do p = 1, ninf
            call next_rand_idx(rng, 2*n*n, pos)
            vin(1 + pos) = MERGE(nan_pay(9), nan_pay(10), MOD(pos, 2) == 0)
         end do
         call run_zgeev_case(u, id, n, vin(1:1 + 2*n*n))
      end do
   end subroutine emit_zgeev

end program gen_gyre_lapack_nan_oracle

subroutine xerbla(srname, info)
   ! Records the first argument error of a ZGEEV row (#1988). Anywhere else an
   ! argument error stops the generator, as the SDK XERBLA does.
   use xerbla_1988
   implicit none
   character(*), intent(in) :: srname
   integer, intent(in)      :: info
   if (.not. xerbla_allowed) then
      write(*, '(A,A,A,I0)') 'XERBLA: ', srname, ' argument ', info
      error stop 1
   end if
   if (xerbla_info == 0) xerbla_info = info
end subroutine xerbla

