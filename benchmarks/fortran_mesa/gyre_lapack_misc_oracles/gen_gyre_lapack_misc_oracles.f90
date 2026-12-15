! Program : gen_gyre_lapack_misc_oracles
! Purpose : exact IEEE-754 reference vectors for the SPYRES ports of ZGEMM
!           (every TRANSA/TRANSB pair), ZTRSM (every SIDE/UPLO/TRANSA/DIAG)
!           and ZGESVX with FACT = 'F', from the MESA SDK x86_64-linux-26.6.1
!           crmath-slot liblapack/libblas that MESA 26.4.1 links (#170).
!
! Usage: gen_gyre_lapack_misc_oracles <out.hex>
!
! Records (tab separated; hex words are IEEE-754 bit patterns, Z16.16,
! each complex element as re im):
!   ZGEMM   id "ta tb m n k"            alpha beta A B C_in      | C_out
!   ZTRSM   id "side uplo ta diag m n"  alpha A B_in             | B_out
!   ZGESVXF id "trans n nrhs equed"     A B AF R C (ipiv in ints) | A B X rcond rpvgrw ferr berr | equed info ipiv
!   ZGETRF  id "m n lda"                A_in                       | A_out                    | info ipiv
! Matrices are column-major with leading dimension equal to their row count (except ZGETRF, where lda >= m).

program gen_gyre_lapack_misc_oracles

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer(INT64)     :: rng_state = 4101842887655102017_INT64
   integer            :: u
   integer            :: id = 0
   character(256)     :: fname

   external :: zgemm, ztrsm, zgesvx, zgetrf

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   call write_header()
   call gemm_all()
   call trsm_all()
   call gesvx_fact_f()
   call getrf_blocked()

   close(u)

contains

   function next_u64() result(r)
      integer(INT64) :: r
      rng_state = IEOR(rng_state, SHIFTR(rng_state, 12))
      rng_state = IEOR(rng_state, SHIFTL(rng_state, 25))
      rng_state = IEOR(rng_state, SHIFTR(rng_state, 27))
      r = rng_state*2685821657736338717_INT64
   end function next_u64

   function rnd_u() result(x)
      real(RD) :: x
      x = REAL(SHIFTR(next_u64(), 11), RD)*2._RD**(-53)*2._RD - 1._RD
   end function rnd_u

   function rnd_c() result(z)
      complex(RD) :: z
      real(RD)    :: re, im
      re = rnd_u()
      im = rnd_u()
      z = CMPLX(re, im, RD)
   end function rnd_c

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

   subroutine emit_r(x)
      real(RD), intent(in) :: x(:)
      integer              :: i
      do i = 1, SIZE(x)
         write(u, '(A,A)', ADVANCE='NO') hx(x(i)), ' '
      end do
   end subroutine emit_r

   subroutine emit_c(z)
      complex(RD), intent(in) :: z(:)
      call emit_r(TRANSFER(z, [0._RD]))
   end subroutine emit_c

   subroutine tab()
      write(u, '(A)', ADVANCE='NO') CHAR(9)
   end subroutine tab

   subroutine write_header()
      write(u, '(A)') '# SPYRES GYRE ZGEMM / ZTRSM / ZGESVX(FACT=F) / ZGETRF(blocked) reference vectors (#170)'
      write(u, '(A)') '# mesa_version: r26.4.1'
      write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(u, '(A)') '# mesa_zenodo_record: 19722306'
      write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
      write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
      write(u, '(A)') '# libraries: SDK crmath math slot liblapack.a / libblas.a (Reference LAPACK 3.12.0, gfortran -O2 -fPIC)'
      write(u, '(A)') '# generator: benchmarks/fortran_mesa/gyre_lapack_misc_oracles/gen_gyre_lapack_misc_oracles.f90'
   end subroutine write_header

   ! Fills z with random values; kind 1 sprinkles -0, NaN and +-Inf, kind 2
   ! sets every third element to exact zero.
   subroutine fill(z, kind)
      complex(RD), intent(out) :: z(:)
      integer, intent(in)      :: kind
      integer                  :: i
      do i = 1, SIZE(z)
         z(i) = rnd_c()
      end do
      if (kind == 1 .and. SIZE(z) >= 4) then
         z(1) = CMPLX(mkreal(INT(Z'8000000000000000', INT64)), 0.5_RD, RD)
         z(2) = CMPLX(mkreal(INT(Z'7FF8000000000000', INT64)), -0.25_RD, RD)
         z(3) = CMPLX(0.75_RD, mkreal(INT(Z'7FF0000000000000', INT64)), RD)
         z(4) = CMPLX(mkreal(INT(Z'FFF0000000000000', INT64)), mkreal(INT(Z'8000000000000000', INT64)), RD)
      else if (kind == 2) then
         do i = 1, SIZE(z), 3
            z(i) = (0._RD, 0._RD)
         end do
      end if
   end subroutine fill

   subroutine gemm_one(ta, tb, m, n, k, alpha, beta, kind)
      character, intent(in)   :: ta, tb
      integer, intent(in)     :: m, n, k, kind
      complex(RD), intent(in) :: alpha, beta
      integer                 :: ra, ca, rb, cb
      complex(RD), allocatable :: a(:), b(:), c(:), c_in(:)
      if (ta == 'N') then
         ra = m; ca = k
      else
         ra = k; ca = m
      end if
      if (tb == 'N') then
         rb = k; cb = n
      else
         rb = n; cb = k
      end if
      allocate(a(MAX(1, ra)*ca), b(MAX(1, rb)*cb), c(MAX(1, m)*n))
      call fill(a, kind)
      call fill(b, 0)
      call fill(c, 0)
      c_in = c
      call zgemm(ta, tb, m, n, k, alpha, a, MAX(1, ra), b, MAX(1, rb), beta, c, MAX(1, m))
      id = id + 1
      write(u, '(A,A,I0,A,A,A,A,A,I0,A,I0,A,I0,A)', ADVANCE='NO') 'ZGEMM', CHAR(9), id, CHAR(9), &
         ta, ' ', tb, ' ', m, ' ', n, ' ', k, CHAR(9)
      call emit_c([alpha, beta])
      call emit_c(a)
      call emit_c(b)
      call emit_c(c_in)
      call tab()
      call emit_c(c)
      write(u, '(A)') ''
   end subroutine gemm_one

   subroutine gemm_all()
      character   :: tr(3) = ['N', 'T', 'C']
      complex(RD) :: alphas(3), betas(3)
      integer     :: ia, ib, ial, ibe
      alphas = [(0._RD, 0._RD), (1._RD, 0._RD), (0.75_RD, -0.375_RD)]
      betas = [(0._RD, 0._RD), (1._RD, 0._RD), (-0.5_RD, 0.25_RD)]
      do ia = 1, 3
         do ib = 1, 3
            do ial = 1, 3
               do ibe = 1, 3
                  call gemm_one(tr(ia), tr(ib), 3, 4, 2, alphas(ial), betas(ibe), 0)
               end do
            end do
            call gemm_one(tr(ia), tr(ib), 4, 3, 5, rnd_c(), rnd_c(), 0)
            call gemm_one(tr(ia), tr(ib), 3, 3, 3, rnd_c(), rnd_c(), 1)
            call gemm_one(tr(ia), tr(ib), 2, 3, 4, rnd_c(), (0._RD, 0._RD), 1)
            call gemm_one(tr(ia), tr(ib), 3, 2, 0, rnd_c(), rnd_c(), 0)
            call gemm_one(tr(ia), tr(ib), 1, 1, 1, rnd_c(), rnd_c(), 0)
         end do
      end do
   end subroutine gemm_all

   subroutine trsm_one(side, uplo, ta, diag, m, n, alpha, kind)
      character, intent(in)   :: side, uplo, ta, diag
      integer, intent(in)     :: m, n, kind
      complex(RD), intent(in) :: alpha
      integer                 :: na, i
      complex(RD), allocatable :: a(:), b(:), b_in(:)
      if (side == 'L') then
         na = m
      else
         na = n
      end if
      allocate(a(na*na), b(m*n))
      call fill(a, MERGE(2, 0, kind == 2))
      do i = 1, na
         a((i-1)*na + i) = a((i-1)*na + i) + (2._RD, 0.5_RD)
      end do
      call fill(b, MERGE(1, 0, kind == 1))
      b_in = b
      call ztrsm(side, uplo, ta, diag, m, n, alpha, a, na, b, MAX(1, m))
      id = id + 1
      write(u, '(A,A,I0,A,A,A,A,A,A,A,A,A,I0,A,I0,A)', ADVANCE='NO') 'ZTRSM', CHAR(9), id, CHAR(9), &
         side, ' ', uplo, ' ', ta, ' ', diag, ' ', m, ' ', n, CHAR(9)
      call emit_c([alpha])
      call emit_c(a)
      call emit_c(b_in)
      call tab()
      call emit_c(b)
      write(u, '(A)') ''
   end subroutine trsm_one

   subroutine trsm_all()
      character :: sides(2) = ['L', 'R'], uplos(2) = ['U', 'L']
      character :: tr(3) = ['N', 'T', 'C'], diags(2) = ['N', 'U']
      integer   :: is, iu, it, id_
      do is = 1, 2
         do iu = 1, 2
            do it = 1, 3
               do id_ = 1, 2
                  call trsm_one(sides(is), uplos(iu), tr(it), diags(id_), 3, 4, (1._RD, 0._RD), 0)
                  call trsm_one(sides(is), uplos(iu), tr(it), diags(id_), 4, 3, rnd_c(), 0)
                  call trsm_one(sides(is), uplos(iu), tr(it), diags(id_), 4, 4, rnd_c(), 2)
                  call trsm_one(sides(is), uplos(iu), tr(it), diags(id_), 4, 4, rnd_c(), 1)
                  call trsm_one(sides(is), uplos(iu), tr(it), diags(id_), 2, 3, (0._RD, 0._RD), 0)
               end do
            end do
         end do
      end do
   end subroutine trsm_all

   ! ZGESVX('F', ...) with the given factors and scalings; records inputs and
   ! outputs.
   subroutine gesvx_f(trans, n, nrhs, a_in, b_in, af, ipiv, equed_in, r, c)
      character, intent(in)   :: trans, equed_in
      integer, intent(in)     :: n, nrhs, ipiv(n)
      complex(RD), intent(in) :: a_in(n, n), b_in(n, nrhs), af(n, n)
      real(RD), intent(in)    :: r(n), c(n)
      complex(RD) :: a(n, n), b(n, nrhs), x(n, nrhs), afw(n, n), work(2*n)
      real(RD)    :: rw(n), cw(n), ferr(nrhs), berr(nrhs), rwork(2*n), rcond
      integer     :: ipw(n), info
      character   :: equed
      a = a_in
      b = b_in
      afw = af
      ipw = ipiv
      rw = r
      cw = c
      equed = equed_in
      x = (0._RD, 0._RD)
      ferr = 0._RD
      berr = 0._RD
      rcond = 0._RD
      rwork = 0._RD
      call zgesvx('F', trans, n, nrhs, a, n, afw, n, ipw, equed, rw, cw, b, n, x, n, &
         rcond, ferr, berr, work, rwork, info)
      id = id + 1
      write(u, '(A,A,I0,A,A,A,I0,A,I0,A,A,A)', ADVANCE='NO') 'ZGESVXF', CHAR(9), id, CHAR(9), &
         trans, ' ', n, ' ', nrhs, ' ', equed_in, CHAR(9)
      call emit_c(RESHAPE(a_in, [n*n]))
      call emit_c(RESHAPE(b_in, [n*nrhs]))
      call emit_c(RESHAPE(af, [n*n]))
      call emit_r(r)
      call emit_r(c)
      call tab()
      write(u, '(*(I0,:,1X))', ADVANCE='NO') ipiv
      call tab()
      call emit_c(RESHAPE(a, [n*n]))
      call emit_c(RESHAPE(b, [n*nrhs]))
      call emit_c(RESHAPE(x, [n*nrhs]))
      call emit_r([rcond, rwork(1)])
      call emit_r(ferr)
      call emit_r(berr)
      call tab()
      write(u, '(I0,1X,I0)') ICHAR(equed), info
   end subroutine gesvx_f

   ! FACT = 'E' first (equilibrated A, factors, EQUED, R, C), then FACT = 'F'
   ! with those, on the original B.
   subroutine e_then_f(trans, n, nrhs, a_in, b_in)
      character, intent(in)   :: trans
      integer, intent(in)     :: n, nrhs
      complex(RD), intent(in) :: a_in(n, n), b_in(n, nrhs)
      complex(RD) :: a(n, n), af(n, n), b(n, nrhs), x(n, nrhs), work(2*n)
      real(RD)    :: r(n), c(n), ferr(nrhs), berr(nrhs), rwork(2*n), rcond
      integer     :: ipiv(n), info
      character   :: equed
      a = a_in
      b = b_in
      af = (0._RD, 0._RD)
      x = (0._RD, 0._RD)
      r = 0._RD
      c = 0._RD
      ipiv = 0
      equed = 'N'
      call zgesvx('E', trans, n, nrhs, a, n, af, n, ipiv, equed, r, c, b, n, x, n, &
         rcond, ferr, berr, work, rwork, info)
      if (info /= 0 .and. info /= n + 1) return
      call gesvx_f(trans, n, nrhs, a, b_in, af, ipiv, equed, r, c)
   end subroutine e_then_f

   subroutine gesvx_fact_f()
      character   :: tr(3) = ['N', 'T', 'C'], eq(4) = ['N', 'R', 'C', 'B']
      integer, parameter :: n = 4, nrhs = 2
      complex(RD) :: a(n, n), b(n, nrhs), af(n, n)
      real(RD)    :: r(n), c(n)
      integer     :: it, ie, rep, i, j, ipiv(n), info
      do it = 1, 3
         do rep = 1, 4
            ! ordinary and row/column scaled matrices (EQUED from FACT = 'E')
            call fill_m(a)
            call fill_m(b)
            do i = 1, n
               a(i, :) = a(i, :)*2._RD**(10*MODULO(rep*i, 3) - 10)
            end do
            do j = 1, n
               a(:, j) = a(:, j)*2._RD**(12*MODULO(rep + j, 2)*(rep/2) - 6)
            end do
            call e_then_f(tr(it), n, nrhs, a, b)
         end do
         ! explicit EQUED with given positive R and C, AF from ZGETRF of A
         do ie = 1, 4
            call fill_m(a)
            call fill_m(b)
            do i = 1, n
               a(i, i) = a(i, i) + (3._RD, 0._RD)
               r(i) = 0.5_RD + ABS(rnd_u())
               c(i) = 0.25_RD + ABS(rnd_u())*4._RD
            end do
            af = a
            call zgetrf(n, n, af, n, ipiv, info)
            call gesvx_f(tr(it), n, nrhs, a, b, af, ipiv, eq(ie), r, c)
         end do
      end do
   end subroutine gesvx_fact_f

   subroutine getrf_one(m, n, lda, kind)
      integer, intent(in) :: m, n, lda, kind
      complex(RD), allocatable :: a(:), a_in(:)
      integer, allocatable     :: ipiv(:)
      integer                  :: mn, i, j, info
      mn = MIN(m, n)
      allocate(a(lda*n), ipiv(mn))
      call fill(a, 0)
      if (kind == 1) then
         ! Singular in panel 1 (exact zero col 5 -> info = 5) and panel 2
         ! (exact zero col 67 -> panel 2 iinfo = 3, must keep info = 5).
         a((5-1)*lda + 1 : 5*lda) = (0._RD, 0._RD)
         a((67-1)*lda + 1 : 67*lda) = (0._RD, 0._RD)
      else if (kind == 2) then
         ! Force pivoting across panels by amplifying row 68, while making
         ! col 67 identically zero so panel 1 stays nonsingular and panel 2
         ! hits exact singularity at column 67 (info = 67).
         do j = 1, n
            a((j-1)*lda + MIN(m, 68)) = a((j-1)*lda + MIN(m, 68)) + (8._RD, -3._RD)
         end do
         a((67-1)*lda + 1 : 67*lda) = (0._RD, 0._RD)
      else if (kind == 3) then
         ! Subnormal diagonal scale below SFMIN (~2.2e-308) to hit ZGETRF2's
         ! CRMATH abs_c >= SFMIN else branch inside blocked ZGETRF.
         do j = 1, n
            do i = 1, m
               a((j-1)*lda + i) = a((j-1)*lda + i) * 1.0D-310
            end do
         end do
      end if
      a_in = a
      ipiv = 0
      info = 0
      call zgetrf(m, n, a, lda, ipiv, info)
      id = id + 1
      write(u, '(A,A,I0,A,I0,A,I0,A,I0,A)', ADVANCE='NO') 'ZGETRF', CHAR(9), id, CHAR(9), &
         m, ' ', n, ' ', lda, CHAR(9)
      call emit_c(a_in)
      call tab()
      call emit_c(a)
      call tab()
      write(u, '(*(I0,:,1X))') info, ipiv
   end subroutine getrf_one

   subroutine getrf_blocked()
      call getrf_one(70, 70, 70, 0)
      call getrf_one(70, 70, 74, 0)
      call getrf_one(130, 68, 130, 0)
      call getrf_one(68, 130, 68, 0)
      call getrf_one(130, 130, 130, 0)
      call getrf_one(70, 70, 70, 1)
      call getrf_one(70, 70, 70, 2)
      call getrf_one(70, 70, 70, 3)
   end subroutine getrf_blocked

   subroutine fill_m(z)
      complex(RD), intent(out) :: z(:, :)
      integer                  :: i, j
      do j = 1, SIZE(z, 2)
         do i = 1, SIZE(z, 1)
            z(i, j) = rnd_c()
         end do
      end do
   end subroutine fill_m

end program gen_gyre_lapack_misc_oracles
