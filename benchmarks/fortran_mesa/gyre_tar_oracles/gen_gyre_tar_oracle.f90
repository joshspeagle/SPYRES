! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE TAR oracle driver: tar_eigen_m lambda (Hough eigenvalues through
! LA_STEVR and the quad-precision bisection), tar_fit_m lambda_r_/lambda_c_
! of the fit table gyre/gyre/data/tar/tar_fit.m+1.k+0.h5, and CRMATH's
! complex atan, linked against MESA 26.4.1's libgyre.a and the SDK crmath
! math slot. Rows: E q m k lambda | R q lambda | C qr qi lr li | A zr zi ar ai
! (values as Z16.16).

program gen_gyre_tar_oracle
   use forum_m, only: RD, hdf5io_t, OPEN_FILE_RO
   use math_m
   use tar_eigen_m, only: lambda
   use tar_fit_m
   use ISO_FORTRAN_ENV, only: INT64, compiler_version
   implicit none

   character(len=512) :: out_path, ver_path, h5_path, ver_str, sdk_str
   integer :: iout = 20, iver, i, m, k, j
   real(RD) :: q, lam
   complex(RD) :: z, w
   type(tar_fit_t) :: tf
   type(hdf5io_t) :: hi
   real(RD), parameter :: qs(9) = [-30._RD, -3._RD, -0.7_RD, -0.05_RD, 0._RD, &
                                    0.02_RD, 0.9_RD, 4._RD, 25._RD]

   call get_command_argument(1, out_path)
   call get_command_argument(2, ver_path)
   call get_command_argument(3, h5_path)
   open (newunit=iver, file=trim(ver_path), status='old', action='read')
   read (iver, '(A)') ver_str
   close (iver)
   call get_environment_variable('MESASDK_VERSION', sdk_str)
   call init_math()

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A)') '# MESA version: ', trim(ver_str)
   write (iout, '(A,A)') '# compiler: ', compiler_version()
   write (iout, '(A,A)') '# MESA SDK: ', trim(sdk_str)
   write (iout, '(A)') '# GYRE TAR oracle (libgyre.a); rows E/R/C/A, see README.md'

   do m = -2, 2
      do k = 0, 3
         do i = 1, SIZE(qs)
            q = qs(i)
            if (m*q < -10._RD) cycle
            lam = lambda(q, m, k)
            write (iout, '(A,1X,Z16.16,1X,I0,1X,I0,1X,Z16.16)') 'E', q, m, k, lam
         end do
      end do
   end do

   hi = hdf5io_t(trim(h5_path), OPEN_FILE_RO)
   call read(hi, tf)
   call hi%final()
   do i = 1, SIZE(qs)
      write (iout, '(A,1X,Z16.16,1X,Z16.16)') 'R', qs(i), tf%lambda(qs(i))
      do j = -2, 2
         z = CMPLX(qs(i), 0.1_RD*j, RD)
         w = tf%lambda(z)
         write (iout, '(A,4(1X,Z16.16))') 'C', REAL(z), AIMAG(z), REAL(w), AIMAG(w)
      end do
   end do

   do i = 1, SIZE(qs)
      do j = -3, 3
         z = CMPLX(qs(i), 0.5_RD*j, RD)
         if (REAL(z) == 0._RD .AND. ABS(AIMAG(z)) == 1._RD) cycle
         w = atan(z)
         write (iout, '(A,4(1X,Z16.16))') 'A', REAL(z), AIMAG(z), REAL(w), AIMAG(w)
      end do
   end do
   close (iout)
end program gen_gyre_tar_oracle
