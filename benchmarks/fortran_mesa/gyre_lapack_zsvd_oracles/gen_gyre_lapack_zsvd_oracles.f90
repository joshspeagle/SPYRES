! Program : gen_gyre_lapack_zsvd_oracles
! Purpose : exact IEEE-754 reference records for the SPYRES port of ZGESVD
!           (every JOBU/JOBVT, every path, every workspace variant) and the
!           routines ported with it: DLASQ1 (DLASQ2-6), DLASRT, ZLANGE,
!           ZLASR, ZGEBRD (blocked, both bidiagonal forms), ZGEQRF, ZGELQF,
!           ZUNGQR, ZUNGLQ, ZUNMQR, ZUNMLQ, ZLARFT, ZLARFB and ZGEMM, from the
!           MESA SDK x86_64-linux-26.6.1 crmath-slot liblapack/libblas that
!           MESA 26.4.1 links.
!
! Usage: gen_gyre_lapack_zsvd_oracles <out.tsv>
!
! Every record is one call. Tab separated columns:
!   ROUTINE id "parameters" outputs
! Inputs are not written: each record reseeds a shift-register generator
! with SEED0 + 7919*id and draws its inputs in the order documented at each
! routine, so the replay test regenerates them exactly. Every input array
! is filled over its whole declared storage in column-major order, each
! complex entry as re = rnd(), then im = rnd(), with
!   rnd() = REAL(SHIFTR(state, 11)) * 2**-53 * 2 - 1
! after one xorshift step (12, 25, 27) of the 64-bit state.
! Outputs are IEEE-754 words (Z16.16), complex entries as (re, im). An output
! array of more than 64 words is written as one word, the hash
!   h = 0;  h = ISHFTC(IEOR(h, ISHFTC(w_k, MOD(k, 61) + 1)), 13),  k = 0, 1, ...
! over its words w_k.

program gen_gyre_lapack_zsvd_oracles

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer(INT64), parameter :: SEED0 = 88172645463325252_INT64
   integer(INT64)     :: rng_state
   integer            :: u
   integer            :: id = 0
   character(256)     :: fname
   character, parameter :: JOBS(4) = ['A', 'S', 'O', 'N']

   external :: zgesvd, dlasq1, dlasrt, zlasr, zgebrd, zgeqrf, zgelqf, zungqr, &
      zunglq, zunmqr, zunmlq, zlarft, zlarfb, zgemm
   real(RD), external :: zlange

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   call write_header()
   call svd_all()
   call dlasq1_all()
   call dlasrt_all()
   call zlange_all()
   call zlasr_all()
   call zgebrd_all()
   call zqr_all()
   call zunm_all()
   call zlarft_all()
   call zlarfb_all()
   call zgemm_all()

   close(u)

contains

   subroutine reseed()
      id = id + 1
      rng_state = SEED0 + 7919_INT64*INT(id, INT64)
   end subroutine reseed

   function rnd() result(x)
      real(RD) :: x
      rng_state = IEOR(rng_state, SHIFTR(rng_state, 12))
      rng_state = IEOR(rng_state, SHIFTL(rng_state, 25))
      rng_state = IEOR(rng_state, SHIFTR(rng_state, 27))
      x = REAL(SHIFTR(rng_state, 11), RD)*2._RD**(-53)*2._RD - 1._RD
   end function rnd

   subroutine fill_c(z)
      complex(RD), intent(out) :: z(:)
      integer  :: k
      real(RD) :: re, im
      do k = 1, SIZE(z)
         re = rnd()
         im = rnd()
         z(k) = CMPLX(re, im, RD)
      end do
   end subroutine fill_c

   subroutine fill_r(x)
      real(RD), intent(out) :: x(:)
      integer :: k
      do k = 1, SIZE(x)
         x(k) = rnd()
      end do
   end subroutine fill_r

   function hx(x) result(h)
      real(RD), intent(in) :: x
      character(16)        :: h
      write(h, '(Z16.16)') TRANSFER(x, 0_INT64)
   end function hx

   function hi(i) result(h)
      integer, intent(in) :: i
      character(16)       :: h
      write(h, '(Z16.16)') INT(i, INT64)
   end function hi

   subroutine emit_r(x)
      real(RD), intent(in) :: x(:)
      integer              :: k
      integer(INT64)       :: h
      if (SIZE(x) <= 64) then
         do k = 1, SIZE(x)
            write(u, '(A,A)', ADVANCE='NO') hx(x(k)), ' '
         end do
      else
         h = 0_INT64
         do k = 1, SIZE(x)
            h = ISHFTC(IEOR(h, ISHFTC(TRANSFER(x(k), 0_INT64), MOD(k-1, 61) + 1)), 13)
         end do
         write(u, '(A,A)', ADVANCE='NO') hx(TRANSFER(h, 0._RD)), ' '
      end if
   end subroutine emit_r

   subroutine emit_c(z)
      complex(RD), intent(in) :: z(:)
      call emit_r(TRANSFER(z, [0._RD]))
   end subroutine emit_c

   subroutine emit_i(i)
      integer, intent(in) :: i
      write(u, '(A,A)', ADVANCE='NO') hi(i), ' '
   end subroutine emit_i

   subroutine start(name, params)
      character(*), intent(in) :: name, params
      write(u, '(A,A,I0,A,A,A)', ADVANCE='NO') name, CHAR(9), id, CHAR(9), TRIM(params), CHAR(9)
   end subroutine start

   subroutine finish()
      write(u, '(A)') ''
   end subroutine finish

   subroutine write_header()
      write(u, '(A)') '# SPYRES GYRE ZGESVD and LAPACK SVD-callee reference records (#170)'
      write(u, '(A)') '# mesa_version: r26.4.1'
      write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(u, '(A)') '# mesa_zenodo_record: 19722306'
      write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
      write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
      write(u, '(A)') '# libraries: SDK crmath math slot liblapack.a / libblas.a (Reference LAPACK 3.12.0, gfortran -O2 -fPIC)'
      write(u, '(A)') '# generator: benchmarks/fortran_mesa/gyre_lapack_zsvd_oracles/gen_gyre_lapack_zsvd_oracles.f90'
      write(u, '(A)') '# columns: routine, id, parameters, outputs (Z16.16 words; arrays over 64 words as one hash word)'
   end subroutine write_header

   ! ------------------------------------------------------------------ ZGESVD

   ! MINWRK of zgesvd.f:311-614.
   function minwrk(jobu, jobvt, m, n) result(w)
      character, intent(in) :: jobu, jobvt
      integer, intent(in)   :: m, n
      integer :: w, mnthr
      mnthr = INT(REAL(MIN(m, n))*1.6E0)
      w = 1
      if (MIN(m, n) == 0) return
      if (m >= n) then
         if (m >= mnthr .and. jobu == 'N') then
            w = 3*n
         else
            w = 2*n + m
         end if
      else
         if (n >= mnthr .and. jobvt == 'N') then
            w = 3*m
         else
            w = 2*m + n
         end if
      end if
   end function minwrk

   ! Inputs: A(lda, n) (scaled by 2**sexp, or zero when zero is set). U and
   ! VT start as U(k) = (k, -k), VT(k) = (-k, k) over their storage
   ! (ldu x m, ldvt x n), S(k) = -k. Outputs: INFO, WORK(1), S, A, U, VT.
   subroutine svd1(jobu, jobvt, m, n, lda, ldu, ldvt, lwork, sexp, zero)
      character, intent(in) :: jobu, jobvt
      integer, intent(in)   :: m, n, lda, ldu, ldvt, lwork, sexp
      logical, intent(in)   :: zero
      complex(RD) :: a(lda*MAX(n, 1)), uu(ldu*MAX(m, 1)), vt(ldvt*MAX(n, 1))
      complex(RD), allocatable :: work(:)
      real(RD)    :: s(MAX(MIN(m, n), 1)), rwork(MAX(5*MIN(m, n), 1))
      integer     :: k, info
      character(96) :: params

      call reseed()
      call fill_c(a)
      if (zero) a = (0._RD, 0._RD)
      if (sexp /= 0) then
         do k = 1, SIZE(a)
            a(k) = CMPLX(REAL(a(k), RD)*SCALE(1._RD, sexp), AIMAG(a(k))*SCALE(1._RD, sexp), RD)
         end do
      end if
      do k = 1, SIZE(uu)
         uu(k) = CMPLX(REAL(k, RD), -REAL(k, RD), RD)
      end do
      do k = 1, SIZE(vt)
         vt(k) = CMPLX(-REAL(k, RD), REAL(k, RD), RD)
      end do
      do k = 1, SIZE(s)
         s(k) = -REAL(k, RD)
      end do
      rwork = 0._RD
      allocate(work(MAX(lwork, 1)))
      work = (0._RD, 0._RD)
      call zgesvd(jobu, jobvt, m, n, a, lda, s, uu, ldu, vt, ldvt, work, lwork, rwork, info)
      write(params, '(A,1X,A,6(1X,I0),1X,I0,1X,L1)') jobu, jobvt, m, n, lda, ldu, ldvt, lwork, sexp, zero
      call start('ZGESVD', params)
      call emit_i(info)
      call emit_r([REAL(work(1), RD)])
      call emit_r(s(1:MIN(m, n)))
      call emit_c(a)
      call emit_c(uu)
      call emit_c(vt)
      call finish()
   end subroutine svd1

   function query(jobu, jobvt, m, n, lda, ldu, ldvt) result(w)
      character, intent(in) :: jobu, jobvt
      integer, intent(in)   :: m, n, lda, ldu, ldvt
      integer :: w, info
      complex(RD) :: a(1), uu(1), vt(1), wq(1)
      real(RD)    :: s(1), rw(1)
      call zgesvd(jobu, jobvt, m, n, a, lda, s, uu, ldu, vt, ldvt, wq, -1, rw, info)
      w = INT(REAL(wq(1), RD))
   end function query

   ! Every JOBU/JOBVT pair at the workspace sizes that select each variant of
   ! the paths (minimal, just below and at the fast thresholds N*N+3*N and
   ! 2*N*N+3*N, the LDA*N thresholds, the query optimum and above it;
   ! Q + (LDA-MIN(M,N))*MIN(M,N) is WRKBL+(LDA+M)*M of paths 5t and 8t).
   subroutine svd_shape(m, n, lda, ldu, ldvt, dense)
      integer, intent(in) :: m, n, lda, ldu, ldvt
      logical, intent(in) :: dense
      integer :: ju, jv, l, nl, mn, q, lw(13), w0
      mn = MIN(m, n)
      do ju = 1, 4
         do jv = 1, 4
            if (JOBS(ju) == 'O' .and. JOBS(jv) == 'O') cycle
            q = query(JOBS(ju), JOBS(jv), m, n, lda, ldu, ldvt)
            w0 = minwrk(JOBS(ju), JOBS(jv), m, n)
            if (dense) then
               lw = [w0, mn*mn + 3*mn - 1, mn*mn + 3*mn, 2*mn*mn + 3*mn - 1, &
                  2*mn*mn + 3*mn, lda*mn + mn*mn + mn, q - 1, q, q + lda*mn, &
                  q + 2*lda*mn, w0 + (m + n)*5, w0 + 1, q + (lda - mn)*mn]
               nl = 13
            else
               lw(1:3) = [w0, w0 + (m + n)*5, q]
               nl = 3
            end if
            call sort_unique(lw, nl)
            do l = 1, nl
               if (lw(l) < w0) cycle
               call svd1(JOBS(ju), JOBS(jv), m, n, lda, ldu, ldvt, lw(l), 0, .false.)
            end do
         end do
      end do
   end subroutine svd_shape

   subroutine sort_unique(v, n)
      integer, intent(inout) :: v(:)
      integer, intent(inout) :: n
      integer :: i, j, t, k
      do i = 2, n
         t = v(i)
         j = i - 1
         do while (j >= 1)
            if (v(j) <= t) exit
            v(j+1) = v(j)
            j = j - 1
         end do
         v(j+1) = t
      end do
      k = 1
      do i = 2, n
         if (v(i) /= v(k)) then
            k = k + 1
            v(k) = v(i)
         end if
      end do
      n = k
   end subroutine sort_unique

   subroutine svd_all()
      integer :: e, q
      ! Small shapes: paths 1-9 (9 x 4), 1t-9t (4 x 9), 10 and 10t
      call svd_shape(9, 4, 9, 9, 4, .true.)
      call svd_shape(4, 9, 4, 4, 9, .true.)
      call svd_shape(5, 4, 5, 5, 4, .true.)
      call svd_shape(4, 5, 4, 4, 5, .true.)
      call svd_shape(7, 7, 7, 7, 7, .true.)
      call svd_shape(9, 4, 11, 12, 6, .true.)
      call svd_shape(4, 9, 6, 7, 11, .true.)
      call svd_shape(1, 1, 1, 1, 1, .false.)
      call svd_shape(3, 1, 3, 3, 1, .false.)
      call svd_shape(1, 3, 1, 1, 3, .false.)
      ! Blocked sizes (MIN(M, N) > NX = 128)
      call svd_shape(300, 130, 300, 300, 130, .true.)
      call svd_shape(130, 300, 130, 130, 300, .true.)
      call svd_shape(150, 140, 150, 150, 140, .false.)
      call svd_shape(140, 150, 140, 140, 150, .false.)
      ! Scaling of A below SMLNUM and above BIGNUM, and A = 0
      do e = -1000, 1000, 2000
         q = query('A', 'A', 9, 4, 9, 9, 4)
         call svd1('A', 'A', 9, 4, 9, 9, 4, q, e, .false.)
         call svd1('N', 'N', 9, 4, 9, 9, 4, q, e, .false.)
         q = query('S', 'O', 4, 9, 4, 4, 9)
         call svd1('S', 'O', 4, 9, 4, 4, 9, q, e, .false.)
         q = query('A', 'S', 7, 7, 7, 7, 7)
         call svd1('A', 'S', 7, 7, 7, 7, 7, q, e, .false.)
      end do
      q = query('A', 'A', 5, 4, 5, 5, 4)
      call svd1('A', 'A', 5, 4, 5, 5, 4, q, 0, .true.)
      ! Quick return
      call svd1('A', 'A', 0, 3, 1, 1, 3, 1, 0, .false.)
   end subroutine svd_all

   ! ------------------------------------------------------------- DLASQ1

   ! Inputs: D(n), E(n) (kind 0: as drawn; 1: E = 0; 2: D(2) = 0, D(4) = 0;
   ! 3: graded D(k) = D(k) * 2**-k, E(k) = E(k) * 2**-k; 4: D(k) = 1, E = 1e-20 * E).
   ! Outputs: INFO, D, E.
   subroutine sq1(n, kind)
      integer, intent(in) :: n, kind
      real(RD) :: d(n), e(n), work(4*n)
      integer  :: info, k
      character(32) :: params
      call reseed()
      call fill_r(d)
      call fill_r(e)
      select case (kind)
      case (1)
         e = 0._RD
      case (2)
         if (n >= 2) d(2) = 0._RD
         if (n >= 4) d(4) = 0._RD
      case (3)
         do k = 1, n
            d(k) = d(k)*SCALE(1._RD, -k)
            e(k) = e(k)*SCALE(1._RD, -k)
         end do
      case (4)
         d = 1._RD
         e = e*1.D-20
      end select
      work = 0._RD
      call dlasq1(n, d, e, work, info)
      write(params, '(I0,1X,I0)') n, kind
      call start('DLASQ1', params)
      call emit_i(info)
      call emit_r(d)
      call emit_r(e)
      call finish()
   end subroutine sq1

   subroutine dlasq1_all()
      integer :: n, kind
      integer, parameter :: NS(9) = [1, 2, 3, 4, 5, 10, 25, 60, 140]
      do kind = 0, 4
         do n = 1, 9
            call sq1(NS(n), kind)
         end do
      end do
   end subroutine dlasq1_all

   ! ------------------------------------------------------------- DLASRT

   ! Inputs: D(n), each AINT(10 * rnd()) (repeated values). Outputs: INFO, D.
   subroutine dlasrt_all()
      integer, parameter :: NS(8) = [0, 1, 2, 5, 20, 21, 50, 100]
      integer  :: i, j, info
      real(RD) :: d(100)
      character(16) :: params
      character, parameter :: IDS(2) = ['I', 'D']
      do j = 1, 2
         do i = 1, 8
            call reseed()
            call fill_r(d(1:NS(i)))
            d(1:NS(i)) = AINT(10._RD*d(1:NS(i)))
            call dlasrt(IDS(j), NS(i), d, info)
            write(params, '(A,1X,I0)') IDS(j), NS(i)
            call start('DLASRT', params)
            call emit_i(info)
            call emit_r(d(1:NS(i)))
            call finish()
         end do
      end do
   end subroutine dlasrt_all

   ! ------------------------------------------------------------- ZLANGE

   ! Inputs: A(lda, n); entry k (1-based) scaled by 2**sa if k is odd and by
   ! 2**sb if even (re and im alike). Output: ZLANGE.
   subroutine zlange_all()
      character, parameter :: NORMS(5) = ['M', 'O', 'I', 'F', 'E']
      integer, parameter :: SA(5) = [0, -600, 600, 600, -1074]
      integer, parameter :: SB(5) = [0, -600, 600, -600, 0]
      integer :: i, j, k, s
      integer, parameter :: MS(4) = [1, 6, 9, 0], NN(4) = [1, 4, 7, 3]
      complex(RD) :: a(11*7)
      real(RD)    :: work(11), v, f
      character(48) :: params
      do i = 1, 5
         do s = 1, 5
            do j = 1, 4
               call reseed()
               call fill_c(a(1:(MS(j) + 2)*NN(j)))
               do k = 1, (MS(j) + 2)*NN(j)
                  if (MOD(k, 2) == 1) then
                     f = SCALE(1._RD, SA(s))
                  else
                     f = SCALE(1._RD, SB(s))
                  end if
                  a(k) = CMPLX(REAL(a(k), RD)*f, AIMAG(a(k))*f, RD)
               end do
               v = zlange(NORMS(i), MS(j), NN(j), a, MS(j) + 2, work)
               write(params, '(A,4(1X,I0))') NORMS(i), MS(j), NN(j), SA(s), SB(s)
               call start('ZLANGE', params)
               call emit_r([v])
               call finish()
            end do
         end do
      end do
   end subroutine zlange_all

   ! ------------------------------------------------------------- ZLASR

   ! Inputs: C(len), S(len), A(lda = m + 1, n), len = m - 1 (side L) or
   ! n - 1 (side R). Output: A.
   subroutine zlasr_all()
      character, parameter :: SIDES(2) = ['L', 'R'], PIVS(3) = ['V', 'T', 'B'], DIRS(2) = ['F', 'B']
      integer, parameter :: MS(3) = [5, 7, 1], NN(3) = [7, 5, 4]
      integer :: i, j, k, l, len
      real(RD) :: c(8), s(8)
      complex(RD) :: a(8*7)
      character(32) :: params
      do i = 1, 2
         do j = 1, 3
            do k = 1, 2
               do l = 1, 3
                  call reseed()
                  if (SIDES(i) == 'L') then
                     len = MS(l) - 1
                  else
                     len = NN(l) - 1
                  end if
                  call fill_r(c(1:len))
                  call fill_r(s(1:len))
                  call fill_c(a(1:(MS(l) + 1)*NN(l)))
                  call zlasr(SIDES(i), PIVS(j), DIRS(k), MS(l), NN(l), c, s, a, MS(l) + 1)
                  write(params, '(3(A,1X),I0,1X,I0)') SIDES(i), PIVS(j), DIRS(k), MS(l), NN(l)
                  call start('ZLASR', params)
                  call emit_c(a(1:(MS(l) + 1)*NN(l)))
                  call finish()
               end do
            end do
         end do
      end do
   end subroutine zlasr_all

   ! ------------------------------------------------------------- ZGEBRD

   ! Inputs: A(lda = m + 1, n). Outputs: INFO, A, D, E, TAUQ, TAUP.
   subroutine zgebrd_all()
      integer, parameter :: MS(6) = [140, 150, 5, 8, 200, 135], NN(6) = [150, 140, 8, 5, 135, 200]
      integer :: i, l, m, n, mn, lw(3), info
      complex(RD), allocatable :: a(:), tq(:), tp(:), work(:)
      real(RD), allocatable :: d(:), e(:)
      character(48) :: params
      do i = 1, 6
         m = MS(i)
         n = NN(i)
         mn = MIN(m, n)
         lw = [MAX(1, m, n), (m + n)*5, (m + n)*32]
         do l = 1, 3
            call reseed()
            allocate(a((m + 1)*n), tq(mn), tp(mn), d(mn), e(mn), work(lw(l)))
            call fill_c(a)
            tq = 0
            tp = 0
            d = 0
            e = 0
            call zgebrd(m, n, a, m + 1, d, e, tq, tp, work, lw(l), info)
            write(params, '(I0,1X,I0,1X,I0)') m, n, lw(l)
            call start('ZGEBRD', params)
            call emit_i(info)
            call emit_c(a)
            call emit_r(d)
            call emit_r(e(1:mn-1))
            call emit_c(tq)
            call emit_c(tp)
            call finish()
            deallocate(a, tq, tp, d, e, work)
         end do
      end do
   end subroutine zgebrd_all

   ! ---------------------------------------------- ZGEQRF/ZUNGQR, ZGELQF/ZUNGLQ

   ! Inputs: A(lda = m + 1, n) (QR) or A(lda = m + 1, n) (LQ). The
   ! factorization runs with LWORK = lwf, the generation (M, N, K) with
   ! LWORK = lwg. Outputs: INFO (factor), A, TAU, INFO (generate), A.
   subroutine zqr1(lq, m, n, k, lwf, lwg)
      logical, intent(in) :: lq
      integer, intent(in) :: m, n, k, lwf, lwg
      complex(RD) :: a((m + 1)*n), tau(MIN(m, n)), work(MAX(lwf, lwg, 1))
      integer :: info1, info2
      character(48) :: params
      call reseed()
      call fill_c(a)
      tau = 0
      if (.not. lq) then
         call zgeqrf(m, n, a, m + 1, tau, work, lwf, info1)
      else
         call zgelqf(m, n, a, m + 1, tau, work, lwf, info1)
      end if
      write(params, '(L1,5(1X,I0))') lq, m, n, k, lwf, lwg
      call start('ZQR', params)
      call emit_i(info1)
      call emit_c(a)
      call emit_c(tau)
      if (.not. lq) then
         call zungqr(m, n, k, a, m + 1, tau, work, lwg, info2)
      else
         call zunglq(m, n, k, a, m + 1, tau, work, lwg, info2)
      end if
      call emit_i(info2)
      call emit_c(a)
      call finish()
   end subroutine zqr1

   subroutine zqr_all()
      integer, parameter :: MS(5) = [200, 150, 150, 8, 300], NN(5) = [150, 150, 150, 5, 140]
      integer, parameter :: KS(5) = [150, 135, 150, 5, 140]
      integer :: i, l, lw(3)
      do i = 1, 5
         lw = [NN(i), NN(i)*5, NN(i)*32]
         do l = 1, 3
            call zqr1(.false., MS(i), NN(i), KS(i), lw(l), lw(l))
         end do
         call zqr1(.false., MS(i), NN(i), KS(i), NN(i)*32, NN(i))
         do l = 1, 3
            call zqr1(.true., NN(i), MS(i), KS(i), lw(l), lw(l))
         end do
         call zqr1(.true., NN(i), MS(i), KS(i), NN(i)*32, NN(i))
      end do
   end subroutine zqr_all

   ! ------------------------------------------------------------- ZUNMQR/ZUNMLQ

   ! Inputs: A (QR: nq x k, lda = nq + 1; LQ: k x nq, lda = k + 1), then
   ! C(ldc = m + 1, n). The reflectors come from ZGEQRF/ZGELQF with the
   ! optimal workspace. Outputs: INFO, C.
   subroutine zunm1(lq, side, trans, m, n, k, lwork)
      logical, intent(in) :: lq
      character, intent(in) :: side, trans
      integer, intent(in) :: m, n, k, lwork
      complex(RD), allocatable :: a(:), c(:), work(:)
      complex(RD) :: tau(k)
      integer :: nq, lda, info
      character(48) :: params
      call reseed()
      if (side == 'L') then
         nq = m
      else
         nq = n
      end if
      allocate(work(MAX(lwork, 64*MAX(nq, k), 1)))
      if (.not. lq) then
         lda = nq + 1
         allocate(a(lda*k))
         call fill_c(a)
         call zgeqrf(nq, k, a, lda, tau, work, SIZE(work), info)
      else
         lda = k + 1
         allocate(a(lda*nq))
         call fill_c(a)
         call zgelqf(k, nq, a, lda, tau, work, SIZE(work), info)
      end if
      allocate(c((m + 1)*n))
      call fill_c(c)
      if (.not. lq) then
         call zunmqr(side, trans, m, n, k, a, lda, tau, c, m + 1, work, lwork, info)
      else
         call zunmlq(side, trans, m, n, k, a, lda, tau, c, m + 1, work, lwork, info)
      end if
      write(params, '(L1,1X,A,1X,A,4(1X,I0))') lq, side, trans, m, n, k, lwork
      call start('ZUNM', params)
      call emit_i(info)
      call emit_c(c)
      call finish()
   end subroutine zunm1

   subroutine zunm_all()
      character, parameter :: SIDES(2) = ['L', 'R'], TRS(2) = ['N', 'C']
      integer :: i, j, l, q, m, n, k, nw, lw(3)
      logical :: lq
      do q = 0, 1
         lq = q == 1
         do i = 1, 2
            do j = 1, 2
               do l = 1, 2
                  if (l == 1) then
                     k = 135
                     if (SIDES(i) == 'L') then
                        m = 150
                        n = 40
                     else
                        m = 40
                        n = 150
                     end if
                  else
                     k = 4
                     if (SIDES(i) == 'L') then
                        m = 6
                        n = 3
                     else
                        m = 3
                        n = 6
                     end if
                  end if
                  if (SIDES(i) == 'L') then
                     nw = n
                  else
                     nw = m
                  end if
                  lw = [nw, nw*32 + 65*64, nw*10 + 65*64]
                  call zunm1(lq, SIDES(i), TRS(j), m, n, k, lw(1))
                  call zunm1(lq, SIDES(i), TRS(j), m, n, k, lw(2))
                  call zunm1(lq, SIDES(i), TRS(j), m, n, k, lw(3))
               end do
            end do
         end do
      end do
   end subroutine zunm_all

   ! ------------------------------------------------------------- ZLARFT

   ! Inputs: V (columnwise: n x k, ldv = n + 1; rowwise: k x n, ldv = k + 1),
   ! TAU(k), then T(ldt = k + 1, k). Output: T.
   subroutine zlarft_all()
      character, parameter :: DIRS(2) = ['F', 'B'], STS(2) = ['C', 'R']
      integer, parameter :: NN(2) = [7, 40], KS(2) = [3, 6]
      integer :: i, j, l, n, k, ldv
      complex(RD) :: v(41*40), tau(6), t(7*6)
      character(32) :: params
      do i = 1, 2
         do j = 1, 2
            do l = 1, 2
               n = NN(l)
               k = KS(l)
               call reseed()
               if (STS(j) == 'C') then
                  ldv = n + 1
                  call fill_c(v(1:ldv*k))
               else
                  ldv = k + 1
                  call fill_c(v(1:ldv*n))
               end if
               call fill_c(tau(1:k))
               tau(2) = (0._RD, 0._RD)
               call fill_c(t(1:(k + 1)*k))
               call zlarft(DIRS(i), STS(j), n, k, v, ldv, tau, t, k + 1)
               write(params, '(A,1X,A,1X,I0,1X,I0)') DIRS(i), STS(j), n, k
               call start('ZLARFT', params)
               call emit_c(t(1:(k + 1)*k))
               call finish()
            end do
         end do
      end do
   end subroutine zlarft_all

   ! ------------------------------------------------------------- ZLARFB

   ! Inputs: V (columnwise: nv x k, ldv = nv + 1; rowwise: k x nv,
   ! ldv = k + 1; nv = m for side L, n for side R), T(ldt = k + 1, k),
   ! C(ldc = m + 1, n). Output: C.
   subroutine zlarfb_all()
      character, parameter :: SIDES(2) = ['L', 'R'], TRS(2) = ['N', 'C'], DIRS(2) = ['F', 'B'], STS(2) = ['C', 'R']
      integer :: i, j, l, p, m, n, k, nv, ldv
      complex(RD) :: v(10*9), t(4*3), c(10*9), work(9*3)
      character(32) :: params
      m = 9
      n = 7
      k = 3
      do i = 1, 2
         do j = 1, 2
            do l = 1, 2
               do p = 1, 2
                  call reseed()
                  if (SIDES(i) == 'L') then
                     nv = m
                  else
                     nv = n
                  end if
                  if (STS(p) == 'C') then
                     ldv = nv + 1
                     call fill_c(v(1:ldv*k))
                  else
                     ldv = k + 1
                     call fill_c(v(1:ldv*nv))
                  end if
                  call fill_c(t(1:(k + 1)*k))
                  call fill_c(c(1:(m + 1)*n))
                  work = 0
                  call zlarfb(SIDES(i), TRS(j), DIRS(l), STS(p), m, n, k, v, ldv, t, k + 1, &
                     c, m + 1, work, 9)
                  write(params, '(4(A,1X),I0,1X,I0,1X,I0)') SIDES(i), TRS(j), DIRS(l), STS(p), m, n, k
                  call start('ZLARFB', params)
                  call emit_c(c(1:(m + 1)*n))
                  call finish()
               end do
            end do
         end do
      end do
   end subroutine zlarfb_all

   ! ------------------------------------------------------------- ZGEMM

   ! Inputs: ALPHA, BETA (1-based kind 0: drawn; 1: BETA = 0; 2: ALPHA = 0;
   ! 3: BETA = 1), A(lda = rows + 1, cols), B(ldb = rows + 1, cols),
   ! C(ldc = m + 1, n). Output: C.
   subroutine zgemm_all()
      character, parameter :: TS(3) = ['N', 'T', 'C']
      integer :: i, j, kd, m, n, k, ar, ac, br, bc
      complex(RD) :: alpha(1), beta(1), a(8*7), b(8*7), c(8*7)
      character(32) :: params
      m = 5
      n = 4
      k = 6
      do i = 1, 3
         do j = 1, 3
            do kd = 0, 3
               call reseed()
               call fill_c(alpha)
               call fill_c(beta)
               if (kd == 1) beta = (0._RD, 0._RD)
               if (kd == 2) alpha = (0._RD, 0._RD)
               if (kd == 3) beta = (1._RD, 0._RD)
               if (TS(i) == 'N') then
                  ar = m
                  ac = k
               else
                  ar = k
                  ac = m
               end if
               if (TS(j) == 'N') then
                  br = k
                  bc = n
               else
                  br = n
                  bc = k
               end if
               call fill_c(a(1:(ar + 1)*ac))
               call fill_c(b(1:(br + 1)*bc))
               call fill_c(c(1:(m + 1)*n))
               call zgemm(TS(i), TS(j), m, n, k, alpha(1), a, ar + 1, b, br + 1, beta(1), c, m + 1)
               write(params, '(A,1X,A,1X,I0)') TS(i), TS(j), kd
               call start('ZGEMM', params)
               call emit_c(c(1:(m + 1)*n))
               call finish()
            end do
         end do
      end do
   end subroutine zgemm_all

end program gen_gyre_lapack_zsvd_oracles
