! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE band_sysmtx_m oracle, linked against MESA 26.4.1's libgyre.a:
! band_sysmtx_rt and band_sysmtx_ct filled with exactly representable,
! formula-generated blocks (val below; the replay test rebuilds them), then
! resd_vec_hom/resd_vec_inhom (before factor), factor, det, soln_vec_hom
! and soln_vec_inhom. Rows (values as Z16.16; complex as re im):
!   C <case> <type> n n_e n_i n_o      case header (type r or c)
!   H i dv(i)                           resd_vec_hom(u0)
!   I i dv(i)                           resd_vec_inhom(u0, v_i, v_o)
!   D fraction exponent                 det after factor
!   U i u(i)                            soln_vec_hom
!   S i u(i)                            soln_vec_inhom(v_i, v_o)

program gen_gyre_band_oracle
   use forum_m, only: RD
   use ext_m
   use band_sysmtx_m
   use ISO_FORTRAN_ENV, only: compiler_version
   implicit none

   character(len=512) :: out_path, ver_path, ver_str, sdk_str
   integer :: iout = 20, iver

   call get_command_argument(1, out_path)
   call get_command_argument(2, ver_path)
   open (newunit=iver, file=trim(ver_path), status='old', action='read')
   read (iver, '(A)') ver_str
   close (iver)
   call get_environment_variable('MESASDK_VERSION', sdk_str)

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A)') '# MESA version: ', trim(ver_str)
   write (iout, '(A,A)') '# compiler: ', compiler_version()
   write (iout, '(A,A)') '# MESA SDK: ', trim(sdk_str)
   write (iout, '(A)') '# GYRE band_sysmtx_m oracle (libgyre.a); rows C/H/I/D/U/S, see README.md'

   call run_r(1, 6, 4, 2, 2)
   call run_r(2, 3, 2, 1, 1)
   call run_r(3, 1, 6, 3, 3)
   call run_c(4, 5, 6, 3, 3)
   call run_c(5, 2, 4, 2, 2)
   close (iout)

contains

   ! Exactly representable entry: (MOD(37a + 11b + 7c + s, 19) - 9)/8 + (a+b)/16.
   function val(a, b, c, s) result(v)
      integer, intent(in) :: a, b, c, s
      real(RD)            :: v
      v = REAL(MODULO(37*a + 11*b + 7*c + s, 19) - 9, RD)/8._RD + REAL(a+b, RD)/16._RD
   end function val

   subroutine run_r(ic, n, n_e, n_i, n_o)
      integer, intent(in) :: ic, n, n_e, n_i, n_o
      type(band_sysmtx_rt) :: sm
      real(RD) :: B_i(n_i,n_e), B_o(n_o,n_e), E_l(n_e,n_e), E_r(n_e,n_e)
      real(RD) :: scl_i(n_i), scl_o(n_o), v_i(n_i), v_o(n_o)
      real(RD) :: u0(n_e*(n+1)), u(n_e*(n+1)), dv(n_e*(n+1))
      type(ext_rt) :: det
      integer :: i, j, k
      write (iout, '(A,1X,I0,1X,A,4(1X,I0))') 'C', ic, 'r', n, n_e, n_i, n_o
      sm = band_sysmtx_rt(n, n_e, n_i, n_o)
      do j = 1, n_e
         do i = 1, n_i
            B_i(i,j) = val(i, j, 0, ic)
         end do
         do i = 1, n_o
            B_o(i,j) = val(i, j, 99, ic)
         end do
      end do
      do i = 1, n_i
         scl_i(i) = 1._RD + REAL(i, RD)/4._RD
         v_i(i) = val(i, 0, 50, ic)
      end do
      do i = 1, n_o
         scl_o(i) = 2._RD - REAL(i, RD)/8._RD
         v_o(i) = val(i, 0, 60, ic)
      end do
      call sm%set_B_i(B_i, scl_i)
      do k = 1, n
         do j = 1, n_e
            do i = 1, n_e
               E_l(i,j) = val(i, j, k, ic)
               E_r(i,j) = val(i, j, k+40, ic)
            end do
         end do
         call sm%set_E(k, E_l, E_r, ext_rt(0.75_RD*REAL(k, RD)))
      end do
      call sm%set_B_o(B_o, scl_o)
      do i = 1, n_e*(n+1)
         u0(i) = val(i, 3, 70, ic)
      end do
      dv = sm%resd_vec_hom(u0)
      do i = 1, SIZE(dv)
         write (iout, '(A,1X,I0,1X,Z16.16)') 'H', i, dv(i)
      end do
      dv = sm%resd_vec_inhom(u0, v_i, v_o)
      do i = 1, SIZE(dv)
         write (iout, '(A,1X,I0,1X,Z16.16)') 'I', i, dv(i)
      end do
      call sm%factor()
      det = sm%det()
      write (iout, '(A,1X,Z16.16,1X,I0)') 'D', FRACTION(det), EXPONENT(det)
      u = sm%soln_vec_hom()
      do i = 1, SIZE(u)
         write (iout, '(A,1X,I0,1X,Z16.16)') 'U', i, u(i)
      end do
      u = sm%soln_vec_inhom(v_i, v_o)
      do i = 1, SIZE(u)
         write (iout, '(A,1X,I0,1X,Z16.16)') 'S', i, u(i)
      end do
   end subroutine run_r

   subroutine run_c(ic, n, n_e, n_i, n_o)
      integer, intent(in) :: ic, n, n_e, n_i, n_o
      type(band_sysmtx_ct) :: sm
      complex(RD) :: B_i(n_i,n_e), B_o(n_o,n_e), E_l(n_e,n_e), E_r(n_e,n_e)
      complex(RD) :: scl_i(n_i), scl_o(n_o), v_i(n_i), v_o(n_o)
      complex(RD) :: u0(n_e*(n+1)), u(n_e*(n+1)), dv(n_e*(n+1))
      type(ext_ct) :: det
      complex(RD) :: f
      integer :: i, j, k
      write (iout, '(A,1X,I0,1X,A,4(1X,I0))') 'C', ic, 'c', n, n_e, n_i, n_o
      sm = band_sysmtx_ct(n, n_e, n_i, n_o)
      do j = 1, n_e
         do i = 1, n_i
            B_i(i,j) = CMPLX(val(i, j, 0, ic), val(i, j, 0, ic+5), RD)
         end do
         do i = 1, n_o
            B_o(i,j) = CMPLX(val(i, j, 99, ic), val(i, j, 99, ic+5), RD)
         end do
      end do
      do i = 1, n_i
         scl_i(i) = CMPLX(1._RD + REAL(i, RD)/4._RD, 0.5_RD, RD)
         v_i(i) = CMPLX(val(i, 0, 50, ic), val(i, 0, 50, ic+5), RD)
      end do
      do i = 1, n_o
         scl_o(i) = CMPLX(2._RD - REAL(i, RD)/8._RD, -0.25_RD, RD)
         v_o(i) = CMPLX(val(i, 0, 60, ic), val(i, 0, 60, ic+5), RD)
      end do
      call sm%set_B_i(B_i, scl_i)
      do k = 1, n
         do j = 1, n_e
            do i = 1, n_e
               E_l(i,j) = CMPLX(val(i, j, k, ic), val(i, j, k, ic+5), RD)
               E_r(i,j) = CMPLX(val(i, j, k+40, ic), val(i, j, k+40, ic+5), RD)
            end do
         end do
         call sm%set_E(k, E_l, E_r, ext_ct(CMPLX(0.75_RD*REAL(k, RD), 0.125_RD, RD)))
      end do
      call sm%set_B_o(B_o, scl_o)
      do i = 1, n_e*(n+1)
         u0(i) = CMPLX(val(i, 3, 70, ic), val(i, 3, 70, ic+5), RD)
      end do
      dv = sm%resd_vec_hom(u0)
      do i = 1, SIZE(dv)
         write (iout, '(A,1X,I0,2(1X,Z16.16))') 'H', i, REAL(dv(i)), AIMAG(dv(i))
      end do
      dv = sm%resd_vec_inhom(u0, v_i, v_o)
      do i = 1, SIZE(dv)
         write (iout, '(A,1X,I0,2(1X,Z16.16))') 'I', i, REAL(dv(i)), AIMAG(dv(i))
      end do
      call sm%factor()
      det = sm%det()
      f = FRACTION(det)
      write (iout, '(A,2(1X,Z16.16),1X,I0)') 'D', REAL(f), AIMAG(f), EXPONENT(det)
      u = sm%soln_vec_hom()
      do i = 1, SIZE(u)
         write (iout, '(A,1X,I0,2(1X,Z16.16))') 'U', i, REAL(u(i)), AIMAG(u(i))
      end do
      u = sm%soln_vec_inhom(v_i, v_o)
      do i = 1, SIZE(u)
         write (iout, '(A,1X,I0,2(1X,Z16.16))') 'S', i, REAL(u(i)), AIMAG(u(i))
      end do
   end subroutine run_c

end program gen_gyre_band_oracle
