! Program : gen_gyre_lapack_nan_oracle
! Purpose : exact IEEE-754 reference rows for DLAPY3, ZLARTG, DZNRM2, ZLASSQ,
!           ZLARFG, ZSCAL, ZROT, ZLAQR1, ZLAQR0, ZBDSQR, DLADIV, ZGEMM, ZGEMV,
!           ZGERC, ZLAHQR, ZLAQR3, and ZLAQR5 with NaN, infinite, signed-zero,
!           tiny, huge, and mixed arguments, from the MESA SDK x86_64-linux-26.6.1
!           crmath-slot liblapack/libblas that MESA 26.4.1 links (#1455, #1976,
!           #1981, #1983). Existing sections stay unchanged; new sections pin
!           all routed operand orders (#1980, #1981, #1983).
!
! Usage: gen_gyre_lapack_nan_oracle <out.tsv>
!
! Records (tab separated; reals as Z16.16 bit patterns, complex as re im):
!   DLAPY3  id  x y z             | w
!   DLAPY3P id  x y z             | w       (NaNs with different payloads)
!   ZLARTG  id  f g               | c s r
!   ZLARTGP id  f g               | c s r   (NaNs with different payloads)
!   DZNRM2  id  x(1..n)           | nrm
!   ZLASSQ  id  scl sumsq x(1..n) | scl sumsq
!   ZLARFG  id  alpha x1          | xu_a(re im) xu(re im) tau(re im) xg(re im)
!   ZSCAL   id  za x              | xu(re im) xg(re im)  (unit & incx=2)
!   ZROT    id  c s cx cy         | cx_u cy_u cx_g cy_g  (unit & incx=2)
!   ZLAQR1  id  n h s1 s2         | v(1..n)
!   ZLAQR0  id  defl_hi h00..h11  | info w(1..16)
!   ZBDSQR  id  is_lo d(1..4) e.. | info d(1..4) e(1..3)
!   DLADIV  id  a b c d           | p q
!   ZGEMM   id  ta tb m n k a b A B C | C
!   ZGEMV   id  tr m n ix iy a b A x y | y
!   ZGERC   id  m n ix iy a A x y | A
!   ZLAHQR  id  wt wz ilo ihi H Z | info W H Z
!   ZLAQR3  id  wt wz kt kb nw H Z | ns nd SH H Z
!   ZLAQR5  id  wt wz k22 kt kb ns S H Z | H Z

program gen_gyre_lapack_nan_oracle

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer            :: u, i, j, k, l, id
   character(256)     :: fname
   real(RD)           :: pool(10), ppool(5), qpool(7), w, c
   complex(RD)        :: f, g, s, r
   real(RD), external :: dlapy3

   external :: zlartg, zlassq, zlarfg, zscal, zrot, zlaqr1, zlaqr0, zbdsqr, &
               dladiv, zgemm, zgemv, zgerc, zlahqr, zlaqr3, zlaqr5
   real(RD), external :: dznrm2

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   write(u, '(A)') '# SPYRES GYRE LAPACK/BLAS NaN and special-value rows (#1455, #1976, #1981, #1983)'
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
      real(RD)             :: d(4), e(3), rwork(16), vin(8), vout(8)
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
      vout = [DBLE(info), d(1), d(2), d(3), d(4), e(1), e(2), e(3)]
      id = id + 1
      call write_vec(u, 'ZBDSQR', id, vin, 8, vout, 8)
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
   end subroutine emit_dladiv

   subroutine emit_zgemm(u)
      integer, intent(in) :: u
      character(1)        :: trs(3)
      integer(INT64)      :: rng
      integer             :: id, ta, tb, ivar, m, n, kk, r, c, idx
      complex(RD)         :: alpha, beta, zmA(3, 3), zmB(3, 3), zmC(3, 2)
      real(RD)            :: vin(57), vout(12)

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
               do c = 1, 3
                  do r = 1, 3
                     vin(idx) = REAL(zmA(r, c)); vin(idx + 1) = AIMAG(zmA(r, c))
                     idx = idx + 2
                  end do
               end do
               do c = 1, 3
                  do r = 1, 3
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

               call zgemm(trs(ta), trs(tb), m, n, kk, alpha, zmA, 3, zmB, 3, beta, zmC, 3)

               idx = 1
               do c = 1, 2
                  do r = 1, 3
                     vout(idx) = REAL(zmC(r, c)); vout(idx + 1) = AIMAG(zmC(r, c))
                     idx = idx + 2
                  end do
               end do
               id = id + 1
               call write_vec(u, 'ZGEMM', id, vin, 57, vout, 12)
            end do
         end do
      end do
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
      real(RD)            :: vin(104), vout(111)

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

         vin(1) = MERGE(1._RD, 0._RD, wantt)
         vin(2) = MERGE(1._RD, 0._RD, wantz)
         vin(3) = DBLE(ilo)
         vin(4) = DBLE(ihi)
         idx = 5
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
         call write_vec(u, 'ZLAHQR', id, vin, 104, vout, 111)
      end do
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
   end subroutine emit_zlaqr5

end program gen_gyre_lapack_nan_oracle
