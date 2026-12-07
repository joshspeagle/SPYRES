! Program : gen_gyre_zgesvx_vectors
! Purpose : exact IEEE-754 reference vectors for the SPYRES port of ZGESVX
!           (FACT = 'E') and its callees ZGEEQU, ZLAQGE, ZGETRF, ZGECON,
!           ZGERFS, ZGETRS, ZLANTR, ZLANGE from the MESA SDK
!           x86_64-linux-26.6.1 crmath-slot liblapack/libblas that MESA 26.4.1
!           links (#1301).
!
! Usage: gen_gyre_zgesvx_vectors <out.tsv>
!
! Every record is one ZGESVX call. Tab separated columns:
!   ZGESVX id "trans n nrhs" real_inputs real_outputs int_outputs
! Real inputs are A(n,n) then B(n,nrhs), each complex element as (re, im).
! Real outputs are A, B (equilibrated), AF, X, then RCOND, RPVGRW, FERR(nrhs),
! BERR(nrhs). Integer outputs are EQUED (character code), INFO, IPIV(n).
! Hex words are IEEE-754 bit patterns; unset outputs start as +0.

program gen_gyre_zgesvx_vectors

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer(INT64)     :: rng_state = 88172645463325252_INT64
   integer            :: u
   integer            :: id = 0
   character(256)     :: fname

   external :: zgesvx

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   call write_header()
   call ordinary()
   call ill_conditioned()
   call equilibration()
   call singular()
   call special_values()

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

   function rnd_int(lo, hi) result(i)
      integer, intent(in) :: lo, hi
      integer             :: i
      i = lo + INT(MODULO(SHIFTR(next_u64(), 11), INT(hi-lo+1, INT64)))
   end function rnd_int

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
      write(u, '(A)') '# SPYRES GYRE ZGESVX reference vectors (#1301)'
      write(u, '(A)') '# mesa_version: r26.4.1'
      write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(u, '(A)') '# mesa_zenodo_record: 19722306'
      write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
      write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
      write(u, '(A)') '# libraries: SDK crmath math slot liblapack.a / libblas.a (Reference LAPACK 3.12.0, gfortran -O2 -fPIC)'
      write(u, '(A)') '# generator: benchmarks/fortran_mesa/gyre_zgesvx_vectors/gen_gyre_zgesvx_vectors.f90'
      write(u, '(A)') '# columns: section, id, "trans n nrhs", real inputs (A then B, re im), real outputs (A B AF X rcond rpvgrw ferr berr), int outputs (equed info ipiv)'
   end subroutine write_header

   ! One ZGESVX('E', trans, ...) call and its record.
   subroutine run(trans, n, nrhs, a_in, b_in)
      character, intent(in)    :: trans
      integer, intent(in)      :: n, nrhs
      complex(RD), intent(in)  :: a_in(n, n), b_in(n, nrhs)

      complex(RD) :: a(n, n), af(n, n), b(n, nrhs), x(n, nrhs), work(2*n)
      real(RD)    :: r(n), c(n), ferr(nrhs), berr(nrhs), rwork(2*n), rcond
      integer     :: ipiv(n), info, k
      character   :: equed

      a = a_in
      b = b_in
      af = (0._RD, 0._RD)
      x = (0._RD, 0._RD)
      ferr = 0._RD
      berr = 0._RD
      rcond = 0._RD
      r = 0._RD
      c = 0._RD
      ipiv = 0
      equed = 'N'
      call zgesvx('E', trans, n, nrhs, a, n, af, n, ipiv, equed, r, c, b, n, x, n, &
         rcond, ferr, berr, work, rwork, info)
      ! RWORK(1) holds the reciprocal pivot growth factor
      id = id + 1
      write(u, '(A,A,I0,A,A,A,I0,A,I0,A)', ADVANCE='NO') 'ZGESVX', CHAR(9), id, CHAR(9), trans, ' ', n, ' ', nrhs, CHAR(9)
      call emit_c(RESHAPE(a_in, [n*n]))
      call emit_c(RESHAPE(b_in, [n*nrhs]))
      call tab()
      call emit_c(RESHAPE(a, [n*n]))
      call emit_c(RESHAPE(b, [n*nrhs]))
      call emit_c(RESHAPE(af, [n*n]))
      call emit_c(RESHAPE(x, [n*nrhs]))
      call emit_r([rcond, rwork(1)])
      call emit_r(ferr)
      call emit_r(berr)
      call tab()
      write(u, '(I0,A,I0)', ADVANCE='NO') IACHAR(equed), ' ', info
      do k = 1, n
         write(u, '(A,I0)', ADVANCE='NO') ' ', ipiv(k)
      end do
      write(u, '(A)') ''
   end subroutine run

   subroutine fill_random(n, nrhs, a, b)
      integer, intent(in)       :: n, nrhs
      complex(RD), intent(out)  :: a(n, n), b(n, nrhs)
      integer :: i, j
      do j = 1, n
         do i = 1, n
            a(i, j) = rnd_c()
         end do
      end do
      do j = 1, nrhs
         do i = 1, n
            b(i, j) = rnd_c()
         end do
      end do
   end subroutine fill_random

   subroutine ordinary()
      integer     :: n, nrhs, t, rep
      character   :: tr(3)
      complex(RD), allocatable :: a(:,:), b(:,:)
      tr = ['N', 'T', 'C']
      do rep = 1, 2
         do n = 1, 6
            do nrhs = 1, 2
               do t = 1, 3
                  allocate(a(n, n), b(n, nrhs))
                  call fill_random(n, nrhs, a, b)
                  call run(tr(t), n, nrhs, a, b)
                  deallocate(a, b)
               end do
            end do
         end do
      end do
   end subroutine ordinary

   subroutine ill_conditioned()
      integer     :: n, nrhs, i, j, t
      character   :: tr(3)
      complex(RD), allocatable :: a(:,:), b(:,:)
      tr = ['N', 'T', 'C']
      do n = 2, 9
         do nrhs = 1, 2
            do t = 1, 3
               allocate(a(n, n), b(n, nrhs))
               call fill_random(n, nrhs, a, b)
               do j = 1, n
                  do i = 1, n
                     a(i, j) = CMPLX(1._RD/REAL(i + j - 1, RD), 0.5_RD/REAL(i + j, RD), RD)
                  end do
               end do
               call run(tr(t), n, nrhs, a, b)
               ! Nearly dependent rows
               if (n >= 3) then
                  call fill_random(n, nrhs, a, b)
                  a(2, :) = a(1, :)*(1._RD + 1.e-15_RD)
                  call run(tr(t), n, nrhs, a, b)
               end if
               deallocate(a, b)
            end do
         end do
      end do
   end subroutine ill_conditioned

   subroutine equilibration()
      integer     :: n, nrhs, i, j, k
      real(RD)    :: sr(6), sc(6)
      complex(RD), allocatable :: a(:,:), b(:,:)
      do k = 1, 40
         n = rnd_int(1, 6)
         nrhs = rnd_int(1, 2)
         allocate(a(n, n), b(n, nrhs))
         call fill_random(n, nrhs, a, b)
         select case (MODULO(k, 4))
         case (0)
            ! Row scaling only
            do i = 1, n
               sr(i) = 2._RD**rnd_int(-400, 400)
            end do
            do j = 1, n
               do i = 1, n
                  a(i, j) = a(i, j)*sr(i)
               end do
            end do
         case (1)
            ! Column scaling only
            do j = 1, n
               sc(j) = 2._RD**rnd_int(-400, 400)
            end do
            do j = 1, n
               do i = 1, n
                  a(i, j) = a(i, j)*sc(j)
               end do
            end do
         case (2)
            ! Both
            do i = 1, n
               sr(i) = 2._RD**rnd_int(-300, 300)
               sc(i) = 2._RD**rnd_int(-300, 300)
            end do
            do j = 1, n
               do i = 1, n
                  a(i, j) = a(i, j)*sr(i)*sc(j)
               end do
            end do
         case default
            ! Whole matrix near the underflow or overflow thresholds
            if (MODULO(k, 8) == 3) then
               a = a*2._RD**(-1000)
            else
               a = a*2._RD**1000
            end if
         end select
         call run('N', n, nrhs, a, b)
         call run('C', n, nrhs, a, b)
         deallocate(a, b)
      end do
   end subroutine equilibration

   subroutine singular()
      integer     :: n, nrhs
      complex(RD), allocatable :: a(:,:), b(:,:)
      do n = 1, 5
         nrhs = 1
         allocate(a(n, n), b(n, nrhs))
         ! Zero column and zero row (ZGEEQU INFO > 0)
         call fill_random(n, nrhs, a, b)
         a(:, n) = (0._RD, 0._RD)
         call run('N', n, nrhs, a, b)
         call fill_random(n, nrhs, a, b)
         a(1, :) = (0._RD, 0._RD)
         call run('N', n, nrhs, a, b)
         ! Exactly dependent rows (ZGETRF INFO > 0)
         if (n >= 2) then
            call fill_random(n, nrhs, a, b)
            a(2, :) = a(1, :)
            call run('N', n, nrhs, a, b)
            call run('T', n, nrhs, a, b)
         end if
         deallocate(a, b)
      end do
   end subroutine singular

   subroutine special_values()
      integer     :: n, nrhs, kind, pos_i, pos_j, k
      complex(RD), allocatable :: a(:,:), b(:,:)
      real(RD)    :: sp(5)
      sp(1) = mkreal(INT(Z'7FF8000000000000', INT64))
      sp(2) = mkreal(INT(Z'7FF0000000000000', INT64))
      sp(3) = mkreal(INT(Z'FFF0000000000000', INT64))
      sp(4) = mkreal(INT(Z'8000000000000000', INT64))
      sp(5) = 0._RD
      n = 4
      nrhs = 2
      allocate(a(n, n), b(n, nrhs))
      do kind = 1, 5
         do k = 1, 12
            call fill_random(n, nrhs, a, b)
            pos_i = rnd_int(1, n)
            pos_j = rnd_int(1, n)
            if (MODULO(k, 3) == 0) then
               a(pos_i, pos_j) = CMPLX(sp(kind), AIMAG(a(pos_i, pos_j)), RD)
            else if (MODULO(k, 3) == 1) then
               a(pos_i, pos_j) = CMPLX(REAL(a(pos_i, pos_j)), sp(kind), RD)
            else
               b(pos_i, 1) = CMPLX(sp(kind), 0.25_RD, RD)
            end if
            call run('N', n, nrhs, a, b)
         end do
      end do
      ! First and last element of the matrix
      do kind = 1, 5
         call fill_random(n, nrhs, a, b)
         a(1, 1) = CMPLX(sp(kind), 1._RD, RD)
         call run('N', n, nrhs, a, b)
         call fill_random(n, nrhs, a, b)
         a(n, n) = CMPLX(2._RD, sp(kind), RD)
         call run('C', n, nrhs, a, b)
      end do
      deallocate(a, b)
   end subroutine special_values

end program gen_gyre_zgesvx_vectors
