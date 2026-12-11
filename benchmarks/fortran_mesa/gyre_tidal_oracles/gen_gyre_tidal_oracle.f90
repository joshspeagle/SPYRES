! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE tidal-coefficient oracle driver: tidal_coeff_m (tidal_cbar,
! tidal_Gbar_1..4, tidal_Gbar_E, tidal_Phi_T, tidal_dPhi_T, hansen_X,
! hansen_X_RQ) and the REAL(16) intrinsics cos, sin, atan2 and sqrt
! (libquadmath cosq, sinq, atan2q, sqrtq), linked against MESA 26.4.1's
! libgyre.a and the SDK crmath math slot. Rows (values as Z16.16 for
! real(RD), Z32.32 for REAL(16)):
!   Q x cos(x) sin(x) sqrt(abs(x))
!   A y x atan2(y, x)
!   X e n m k hansen_X hansen_X_RQ
!   T units e l m k cbar Gbar_1 Gbar_2 Gbar_3 Gbar_4 Gbar_E Phi_T dPhi_T

program gen_gyre_tidal_oracle
   use forum_m, only: RD
   use math_m
   use model_par_m, only: model_par_t
   use evol_model_m, only: evol_model_t
   use orbit_par_m, only: orbit_par_t
   use tidal_coeff_m
   use ISO_FORTRAN_ENV, only: compiler_version
   implicit none

   integer, parameter :: QK = SELECTED_REAL_KIND(32)
   character(len=512) :: out_path, ver_path, ver_str, sdk_str
   integer :: iout = 20, iver, i, j, n, m, k, l, iu
   real(QK) :: x, y
   real(RD) :: e
   type(model_par_t) :: ml_p
   type(evol_model_t) :: em
   type(orbit_par_t) :: or_p
   real(RD), parameter :: es(5) = [0._RD, 0.05_RD, 0.3_RD, 0.55_RD, 0.8_RD]
   real(RD), parameter :: xd(14) = [0.1_RD, 0.7853981633974483_RD, 0.8_RD, 1._RD, &
      2.35_RD, 2.4_RD, 3.141592653589793_RD, 4.5_RD, 10._RD, 33.3_RD, &
      157.5_RD, 1.e6_RD, 1.e22_RD, 1.e300_RD]
   character(len=12), parameter :: units(3) = [character(len=12) :: 'NONE', 'CRITICAL', 'HZ']

   call get_command_argument(1, out_path)
   call get_command_argument(2, ver_path)
   open (newunit=iver, file=trim(ver_path), status='old', action='read')
   read (iver, '(A)') ver_str
   close (iver)
   call get_environment_variable('MESASDK_VERSION', sdk_str)
   call init_math()

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A)') '# MESA version: ', trim(ver_str)
   write (iout, '(A,A)') '# compiler: ', compiler_version()
   write (iout, '(A,A)') '# MESA SDK: ', trim(sdk_str)
   write (iout, '(A)') '# GYRE tidal_coeff_m and REAL(16) intrinsics oracle (libgyre.a); rows Q/A/X/T, see README.md'

   ! REAL(16) cos, sin, sqrt: tabulated binary64 inputs (both signs), their
   ! quad thirds (full 113-bit significands) and the quadrature abscissae.
   do i = 1, SIZE(xd)
      do j = -1, 1, 2
         x = j*REAL(xd(i), QK)
         call put_q(x)
         call put_q(x/3._QK)
      end do
   end do
   do n = 1, 64, 21
      do i = 1, 3
         x = ACOS(-1._QK)*(2*n - 0.5_QK*i)/(2*64)
         call put_q(x)
         call put_q(-x*7._QK)
      end do
   end do
   call put_q(0._QK)
   call put_q(1.e-30_QK)

   ! REAL(16) atan2 over the four quadrants, the axes and small/large ratios.
   do i = -3, 3
      do j = -3, 3
         y = i/7._QK
         x = j/5._QK
         call put_a(y, x)
         call put_a(y*1.e40_QK, x)
         call put_a(y, x*1.e40_QK)
         call put_a(3._QK*y, x + 0.3_QK)
      end do
   end do

   ! Hansen coefficients.
   do i = 1, SIZE(es)
      e = es(i)
      do n = -5, -3
         do m = -2, 2
            do k = -2, 3
               or_p = orbit_par_t(Omega_orb=0.25_RD, q=0.8_RD, e=e)
               write (iout, '(A,1X,Z16.16,3(1X,I0),2(1X,Z16.16))') 'X', e, n, m, k, &
                  hansen_X(or_p, n, m, k), hansen_X_RQ(or_p, n, m, k)
            end do
         end do
      end do
   end do

   ! Tidal coefficients on an evol_model_t with M_star = 2e33 g and
   ! R_star = 7e10 cm (the only components the routines read).
   em = evol_model_t([0.1_RD, 0.5_RD, 1._RD], 2.e33_RD, 7.e10_RD, 4.e33_RD, ml_p)
   do iu = 1, SIZE(units)
      do i = 2, SIZE(es)
         e = es(i)
         or_p = orbit_par_t(Omega_orb=0.25_RD, q=0.8_RD, e=e)
         or_p%Omega_orb_units = units(iu)
         if (units(iu) == 'HZ') or_p%Omega_orb = 1.e-5_RD
         do l = 2, 3
            do m = -l, l
               do k = -1, 2
                  write (iout, '(A,1X,A,1X,Z16.16,3(1X,I0),8(1X,Z16.16))') 'T', trim(units(iu)), e, l, m, k, &
                     tidal_cbar(em, or_p, l, m, k), tidal_Gbar_1(em, or_p, l, m, k), &
                     tidal_Gbar_2(em, or_p, l, m, k), tidal_Gbar_3(em, or_p, l, m, k), &
                     tidal_Gbar_4(em, or_p, l, m, k), tidal_Gbar_E(em, or_p, l, m, k), &
                     tidal_Phi_T(em, or_p, 0.7_RD, l, m, k), tidal_dPhi_T(em, or_p, 0.7_RD, l, m, k)
               end do
            end do
         end do
      end do
   end do

   close (iout)

contains

   ! VOLATILE copies keep gfortran from folding the intrinsics at compile
   ! time (MPFR) after inlining, so the rows are libquadmath's results.
   subroutine put_q(xq)
      real(QK), intent(in) :: xq
      real(QK), volatile :: xv
      xv = xq
      write (iout, '(A,4(1X,Z32.32))') 'Q', xv, cos(xv), sin(xv), sqrt(ABS(xv))
   end subroutine put_q

   subroutine put_a(yq, xq)
      real(QK), intent(in) :: yq
      real(QK), intent(in) :: xq
      real(QK), volatile :: yv, xv
      yv = yq
      xv = xq
      write (iout, '(A,3(1X,Z32.32))') 'A', yv, xv, atan2(yv, xv)
   end subroutine put_a

end program gen_gyre_tidal_oracle
