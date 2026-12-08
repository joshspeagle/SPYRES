! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 finite-difference check of eval_charge_of_Fe56_in_He4 at (26.25, 7.15), h = 1e-6.
program fd_ion
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use ionization_lib
   use ion_tables_load
   use mod_ionization
   implicit none
   character(len=512) :: mesa_dir
   integer :: ierr
   real(dp) :: lne, lt, h, v0, vxp, vxm, vyp, vym
   call get_environment_variable('MESA_DIR', mesa_dir)
   call const_init(mesa_dir, ierr); call math_init()
   call ionization_init('ion', '', '', .false., ierr)
   call Load_ion_Table(ierr)
   lne = 26.25d0; lt = 7.15d0; h = 1.0d-6
   v0 = eval_charge_of_Fe56_in_He4(lne, lt, ierr)
   vxp = eval_charge_of_Fe56_in_He4(lne+h, lt, ierr); vxm = eval_charge_of_Fe56_in_He4(lne-h, lt, ierr)
   vyp = eval_charge_of_Fe56_in_He4(lne, lt+h, ierr); vym = eval_charge_of_Fe56_in_He4(lne, lt-h, ierr)
   write(*,'(a,5z17.16)') 'v0 xp xm yp ym: ', v0, vxp, vxm, vyp, vym
   write(*,'(a,2es24.16)') 'FD dx dy: ', (vxp-vxm)/(2*h), (vyp-vym)/(2*h)
end program fd_ion
