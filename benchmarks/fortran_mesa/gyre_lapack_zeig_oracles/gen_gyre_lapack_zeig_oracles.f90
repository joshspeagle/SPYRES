! Program : gen_gyre_lapack_zeig_oracles
! Purpose : exact IEEE-754 reference records for the SPYRES port of the
!           blocked ZGEHRD (ZLAHR2, ZLARFB, ZLARFT) and of ZHSEQR through the
!           multishift ZLAQR0 (ZLAQR1-ZLAQR5, ZTREXC, ZLARTG, ZUNMHR, ZUNMQR)
!           from the MESA SDK x86_64-linux-26.6.1 crmath-slot liblapack and
!           libblas that MESA 26.4.1 links (#170).
!
! Usage: gen_gyre_lapack_zeig_oracles <out.tsv>
!
! Inputs are generated from a seed by the xorshift generator below, which the
! replay test reproduces bit for bit; each record carries a digest of its
! inputs so the replay checks that it rebuilt the same matrices. Matrix
! outputs are recorded as one digest per column, vectors and scalars in full.
! The digest of a sequence of complex values folds the IEEE-754 bits of each
! real and imaginary part in turn: d = IEOR(ISHFTC(d, 7), bits), d = 0 first.
!
! Tab separated columns:
!   section id params input_digest real_outputs column_digests int_outputs
! with
!   ZGEHRD: params "seed n ilo ihi lwork"; real outputs TAU(1:n-1), WORK(1);
!           digests of A(:, j); ints INFO.
!   ZHSEQR: params "seed kind job compz n ilo ihi lwork"; real outputs W(1:n),
!           WORK(1); digests of H(:, j) then Z(:, j) (when COMPZ /= 'N');
!           ints INFO.
!   ZGEEV:  params "seed jobvl jobvr n lwork"; real outputs W(1:n), WORK(1);
!           digests of A(:, j), then VL(:, j) and VR(:, j) when computed;
!           ints INFO.
! LWORK = -1 records are workspace queries: WORK(1) only.

program gen_gyre_lapack_zeig_oracles

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer(INT64)     :: rng_state
   integer            :: u
   integer            :: id = 0
   character(256)     :: fname

   external :: zgehrd, zhseqr, zgeev

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   call write_header()

   ! Blocked ZGEHRD: NB = 32 (optimal LWORK), NB = 4 and NB = 2 from the
   ! workspace, and LWORK one short of N*2 + TSIZE (NB = 1, unblocked).
   call gehrd(101, 136, 1, 136, 136*32 + 4160)
   call gehrd(102, 140, 3, 137, 140*4 + 4160)
   call gehrd(103, 150, 1, 150, 150*2 + 4160)
   call gehrd(104, 140, 1, 140, 140*2 + 4159)
   call gehrd(105, 200, 1, 200, -1)

   ! ZHSEQR: kind 1 random Hessenberg, 2 cyclic shift, 3 graded rows,
   ! 4 random with zero subdiagonals outside ILO:IHI and at N/2.
   call hseqr(201, 1, 'S', 'I', 90, 1, 90, 0)
   call hseqr(202, 1, 'E', 'N', 90, 1, 90, 90)
   call hseqr(203, 1, 'S', 'I', 170, 1, 170, 0)
   call hseqr(204, 2, 'S', 'I', 100, 1, 100, 0)
   call hseqr(205, 3, 'S', 'V', 120, 1, 120, 0)
   call hseqr(206, 4, 'S', 'I', 110, 5, 100, 0)
   call hseqr(207, 1, 'S', 'N', 300, 1, 300, 0)
   call hseqr(208, 1, 'E', 'N', 520, 1, 520, 0)
   call hseqr(209, 1, 'S', 'I', 60, 1, 60, 60)
   call hseqr(210, 1, 'S', 'I', 200, 1, 200, 200)
   call hseqr(211, 1, 'E', 'N', 20, 1, 20, -1)
   call hseqr(212, 1, 'S', 'V', 90, 1, 90, -1)
   call hseqr(213, 1, 'E', 'N', 520, 1, 520, -1)

   ! ZGEEV with GYRE's workspace (2N) and with the optimal workspace.
   call geev(301, 'N', 'N', 80, 160)
   call geev(302, 'V', 'V', 80, 160)
   ! N = 120 keeps ZUNGHR's K = N - 1 at or below ZUNGQR's crossover NX = 128,
   ! so ZUNGQR stays on its unblocked path; ZHSEQR still takes ZLAQR0.
   call geev(303, 'N', 'V', 120, 0)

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

   function hxi(i) result(h)
      integer(INT64), intent(in) :: i
      character(16)              :: h
      write(h, '(Z16.16)') i
   end function hxi

   ! Fold the bits of z(1:m) into d.
   subroutine fold(d, z)
      integer(INT64), intent(inout) :: d
      complex(RD), intent(in)       :: z(:)
      integer                       :: i
      do i = 1, SIZE(z)
         d = IEOR(ISHFTC(d, 7), TRANSFER(REAL(z(i), RD), 0_INT64))
         d = IEOR(ISHFTC(d, 7), TRANSFER(AIMAG(z(i)), 0_INT64))
      end do
   end subroutine fold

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

   ! One digest per column of the n x n matrix a.
   subroutine emit_cols(a, n)
      integer, intent(in)     :: n
      complex(RD), intent(in) :: a(n, n)
      integer(INT64)          :: d
      integer                 :: j
      do j = 1, n
         d = 0_INT64
         call fold(d, a(:, j))
         write(u, '(A,A)', ADVANCE='NO') hxi(d), ' '
      end do
   end subroutine emit_cols

   subroutine tab()
      write(u, '(A)', ADVANCE='NO') CHAR(9)
   end subroutine tab

   subroutine write_header()
      write(u, '(A)') '# SPYRES GYRE LAPACK ZGEHRD / ZHSEQR (ZLAQR0) reference records (#170)'
      write(u, '(A)') '# mesa_version: r26.4.1'
      write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(u, '(A)') '# mesa_zenodo_record: 19722306'
      write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
      write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
      write(u, '(A)') '# libraries: SDK crmath math slot liblapack.a / libblas.a (Reference LAPACK 3.12.0, gfortran -O2 -fPIC)'
      write(u, '(A)') '# generator: benchmarks/fortran_mesa/gyre_lapack_zeig_oracles/gen_gyre_lapack_zeig_oracles.f90'
      write(u, '(A)') '# columns: section, id, params, input digest, real outputs (re im), column digests, int outputs'
   end subroutine write_header

   ! Dense random A(n, n) from seed.
   subroutine dense(seed, n, a)
      integer, intent(in)      :: seed, n
      complex(RD), intent(out) :: a(n, n)
      integer                  :: i, j
      rng_state = INT(seed, INT64)
      do j = 1, n
         do i = 1, n
            a(i, j) = rnd_c()
         end do
      end do
   end subroutine dense

   ! Upper Hessenberg H(n, n) of the given kind from seed.
   subroutine hess(seed, kind, n, ilo, ihi, h)
      integer, intent(in)      :: seed, kind, n, ilo, ihi
      complex(RD), intent(out) :: h(n, n)
      integer                  :: i, j
      rng_state = INT(seed, INT64)
      h = (0._RD, 0._RD)
      select case (kind)
      case (2)
         do i = 1, n - 1
            h(i+1, i) = (1._RD, 0._RD)
         end do
         h(1, n) = (1._RD, 0._RD)
      case default
         do j = 1, n
            do i = 1, MIN(j+1, n)
               h(i, j) = rnd_c()
               if (kind == 3) h(i, j) = h(i, j)*2._RD**(-((i-1)/8))
            end do
         end do
         if (kind == 4) then
            do i = 1, n - 1
               if (i < ilo .or. i >= ihi .or. i == n/2) h(i+1, i) = (0._RD, 0._RD)
            end do
         end if
      end select
   end subroutine hess

   subroutine gehrd(seed, n, ilo, ihi, lwork)
      integer, intent(in) :: seed, n, ilo, ihi, lwork
      complex(RD)         :: a(n, n), tau(MAX(1, n-1))
      complex(RD), allocatable :: work(:)
      integer(INT64)      :: d
      integer             :: info
      call dense(seed, n, a)
      d = 0_INT64
      call fold(d, RESHAPE(a, [n*n]))
      tau = (0._RD, 0._RD)
      allocate(work(MAX(1, lwork)))
      work = (0._RD, 0._RD)
      call zgehrd(n, ilo, ihi, a, n, tau, work, lwork, info)
      id = id + 1
      write(u, '(A,A,I0,A,I0,A,I0,A,I0,A,I0,A,I0,A)', ADVANCE='NO') 'ZGEHRD', CHAR(9), id, CHAR(9), &
         seed, ' ', n, ' ', ilo, ' ', ihi, ' ', lwork, CHAR(9)
      write(u, '(A)', ADVANCE='NO') hxi(d)
      call tab()
      if (lwork /= -1) call emit_c(tau)
      call emit_c(work(1:1))
      call tab()
      if (lwork /= -1) call emit_cols(a, n)
      call tab()
      write(u, '(I0)') info
   end subroutine gehrd

   ! LWORK = 0 asks for the optimal workspace from a query first.
   subroutine hseqr(seed, kind, job, compz, n, ilo, ihi, lwork_in)
      integer, intent(in)   :: seed, kind, n, ilo, ihi, lwork_in
      character, intent(in) :: job, compz
      complex(RD)           :: h(n, n), z(n, n), w(n), wq(1)
      complex(RD), allocatable :: work(:)
      integer(INT64)        :: d
      integer               :: info, lwork
      call hess(seed, kind, n, ilo, ihi, h)
      z = (0._RD, 0._RD)
      if (compz == 'V') then
         block
            integer :: i, j
            do j = 1, n
               do i = 1, n
                  z(i, j) = rnd_c()
               end do
            end do
         end block
      end if
      d = 0_INT64
      call fold(d, RESHAPE(h, [n*n]))
      call fold(d, RESHAPE(z, [n*n]))
      lwork = lwork_in
      if (lwork == 0) then
         call zhseqr(job, compz, n, ilo, ihi, h, n, w, z, n, wq, -1, info)
         lwork = INT(REAL(wq(1), RD))
      end if
      w = (0._RD, 0._RD)
      allocate(work(MAX(1, lwork)))
      work = (0._RD, 0._RD)
      call zhseqr(job, compz, n, ilo, ihi, h, n, w, z, n, work, lwork, info)
      id = id + 1
      write(u, '(A,A,I0,A,I0,A,I0,A,A,A,A,A,I0,A,I0,A,I0,A,I0,A)', ADVANCE='NO') 'ZHSEQR', CHAR(9), id, CHAR(9), &
         seed, ' ', kind, ' ', job, ' ', compz, ' ', n, ' ', ilo, ' ', ihi, ' ', lwork, CHAR(9)
      write(u, '(A)', ADVANCE='NO') hxi(d)
      call tab()
      if (lwork /= -1) call emit_c(w)
      call emit_c(work(1:1))
      call tab()
      if (lwork /= -1) then
         call emit_cols(h, n)
         if (compz /= 'N') call emit_cols(z, n)
      end if
      call tab()
      write(u, '(I0)') info
   end subroutine hseqr

   subroutine geev(seed, jobvl, jobvr, n, lwork_in)
      integer, intent(in)   :: seed, n, lwork_in
      character, intent(in) :: jobvl, jobvr
      complex(RD)           :: a(n, n), vl(n, n), vr(n, n), w(n), wq(1)
      complex(RD), allocatable :: work(:)
      real(RD)              :: rwork(2*n)
      integer(INT64)        :: d
      integer               :: info, lwork
      call dense(seed, n, a)
      d = 0_INT64
      call fold(d, RESHAPE(a, [n*n]))
      lwork = lwork_in
      if (lwork == 0) then
         call zgeev(jobvl, jobvr, n, a, n, w, vl, n, vr, n, wq, -1, rwork, info)
         lwork = INT(REAL(wq(1), RD))
      end if
      w = (0._RD, 0._RD)
      vl = (0._RD, 0._RD)
      vr = (0._RD, 0._RD)
      allocate(work(lwork))
      work = (0._RD, 0._RD)
      call zgeev(jobvl, jobvr, n, a, n, w, vl, n, vr, n, work, lwork, rwork, info)
      id = id + 1
      write(u, '(A,A,I0,A,I0,A,A,A,A,A,I0,A,I0,A)', ADVANCE='NO') 'ZGEEV', CHAR(9), id, CHAR(9), &
         seed, ' ', jobvl, ' ', jobvr, ' ', n, ' ', lwork, CHAR(9)
      write(u, '(A)', ADVANCE='NO') hxi(d)
      call tab()
      call emit_c(w)
      call emit_c(work(1:1))
      call tab()
      call emit_cols(a, n)
      if (jobvl == 'V') call emit_cols(vl, n)
      if (jobvr == 'V') call emit_cols(vr, n)
      call tab()
      write(u, '(I0)') info
   end subroutine geev

end program gen_gyre_lapack_zeig_oracles
