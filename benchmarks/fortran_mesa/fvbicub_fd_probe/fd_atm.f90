! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 finite-difference check of atm_eval_table partials (photosphere table, solar L, R, M).
program fd_atm
   use atm_def, only: ATM_TABLE_PHOTOSPHERE
   use atm_lib, only: atm_init, atm_eval_table, atm_Teff
   use chem_lib, only: chem_init
   use const_def, only: dp, standard_cgrav, Msun, Rsun, Lsun
   use const_lib, only: const_init
   use eos_lib, only: eos_init
   use kap_lib, only: kap_init
   use math_lib, only: math_init, log
   implicit none
   character(len=512) :: mesa_dir
   integer :: ierr
   real(dp) :: eps, rp, rm, z, o(10), op(10), om(10), fdp, fdt, dlnr
   call get_environment_variable('MESA_DIR', mesa_dir)
   call const_init(mesa_dir, ierr); call math_init(); call chem_init('isotopes.data', ierr)
   call eos_init(' ', .true., ierr); call kap_init(.true., ' ', ierr); call atm_init(.false., ierr)
   z = 0.0179_dp; eps = 1.0d-5
   rp = Rsun*(1+eps); rm = Rsun*(1-eps)
   call ev(Lsun, Rsun, o); call ev(Lsun, rp, op); call ev(Lsun, rm, om)
   write(*,'(a,z16.16,1x,z16.16,1x,z16.16,1x,z16.16)') 'base lnT lnP dlnP_dlnR dlnT_dlnR ', o(1), o(6), o(8), o(3)
   write(*,'(a,z16.16,1x,z16.16)') 'plus lnT lnP ', op(1), op(6)
   write(*,'(a,z16.16,1x,z16.16)') 'minus lnT lnP ', om(1), om(6)
   dlnr = log(rp) - log(rm)
   fdp = (op(6)-om(6))/dlnr; fdt = (op(1)-om(1))/dlnr
   write(*,'(a,2es24.16)') 'analytic dlnP_dlnR, FD: ', o(8), fdp
   write(*,'(a,2es24.16)') 'analytic dlnT_dlnR, FD: ', o(3), fdt
contains
   subroutine ev(l, r, out)
      real(dp), intent(in) :: l, r
      real(dp), intent(out) :: out(10)
      call atm_eval_table(l, r, Msun, standard_cgrav, ATM_TABLE_PHOTOSPHERE, z, .false., atm_Teff(l, r), &
         out(1), out(2), out(3), out(4), out(5), out(6), out(7), out(8), out(9), out(10), ierr)
   end subroutine ev
end program fd_atm
