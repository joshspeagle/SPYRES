! Program : gen_gyre_lapack_nan_oracle
! Purpose : exact IEEE-754 reference rows for DLAPY3 and ZLARTG with NaN,
!           infinite, signed-zero, tiny and huge arguments, from the MESA SDK
!           x86_64-linux-26.6.1 crmath-slot liblapack that MESA 26.4.1 links
!           (#1455). The rows pin the operand order of the MAX/MIN calls of
!           both routines, which differs from the source text only for NaN.
!
! Usage: gen_gyre_lapack_nan_oracle <out.tsv>
!
! Records (tab separated; reals as Z16.16 bit patterns, complex as re im):
!   DLAPY3  id  x y z        | w
!   ZLARTG  id  f g          | c s r

program gen_gyre_lapack_nan_oracle

   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, parameter :: RD = KIND(0.D0)
   integer            :: u, i, j, k, l, id
   character(256)     :: fname
   real(RD)           :: pool(10), w, c
   complex(RD)        :: f, g, s, r
   real(RD), external :: dlapy3

   external :: zlartg

   call GET_COMMAND_ARGUMENT(1, fname)
   open(NEWUNIT=u, FILE=TRIM(fname), STATUS='REPLACE', ACTION='WRITE')

   write(u, '(A)') '# SPYRES GYRE LAPACK DLAPY3 / ZLARTG special-value rows (#1455)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesa_zenodo_record: 19722306'
   write(u, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
   write(u, '(A)') '# compiler: GCC version 15.2.0 (gfortran)'
   write(u, '(A)') '# libraries: SDK crmath math slot liblapack.a (Reference LAPACK 3.12.0, gfortran -O2 -fPIC)'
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

   close(u)

contains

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

end program gen_gyre_lapack_nan_oracle
