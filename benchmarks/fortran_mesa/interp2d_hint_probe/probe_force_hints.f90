! SPDX-License-Identifier: GPL-3.0-or-later
! Forces the herm2xy_db entry hints (i,j) to every value in a range and compares all
! atm_eval_table outputs bitwise against hint (0,0), at knot and off-knot queries (#1410).
! Needs the overlay built with bicub_db_hint_probe.patch plus the force variables
! (hint_force_i, hint_force_j) from bicub_db_hint_force.patch.
program probe_force_hints
   use atm_def, only: ATM_TABLE_PHOTOSPHERE, ATM_TABLE_WD_TAU_25, ATM_TABLE_TAU_100, &
      ATM_TABLE_TAU_10, ATM_TABLE_TAU_1, ATM_TABLE_TAU_1M1, ATM_TABLE_DB_WD_TAU_25
   use atm_lib, only: atm_init, atm_eval_table
   use bicub_db, only: hint_force_i, hint_force_j
   use chem_lib, only: chem_init
   use const_def, only: dp, standard_cgrav, Msun, pi, crad, clight
   use const_lib, only: const_init
   use eos_lib, only: eos_init
   use kap_lib, only: kap_init
   use math_lib, only: math_init, exp10, safe_sqrt
   implicit none
   character(len=512) :: mesa_dir
   integer :: ierr, it, ik, kt, kg, ia, ja
   integer(8) :: nq, nbad, nok, nerr
   real(dp) :: cgrav, m, r, l, teff, logg
   real(dp) :: o0(10), o(10)
   integer :: tabs(7)
   real(dp) :: teffs(11), loggs(7)
   integer, parameter :: ivals(3) = [0, 5, 12]
   tabs = [ATM_TABLE_PHOTOSPHERE, ATM_TABLE_TAU_100, ATM_TABLE_TAU_10, ATM_TABLE_TAU_1, &
      ATM_TABLE_TAU_1M1, ATM_TABLE_WD_TAU_25, ATM_TABLE_DB_WD_TAU_25]
   teffs = [4000.0_dp, 5000.0_dp, 5250.0_dp, 5500.0_dp, 6000.0_dp, 5600.0_dp, 3500.0_dp, 8000.0_dp, &
      10000.0_dp, 20000.0_dp, 5123.0_dp]
   loggs = [0.0_dp, 3.0_dp, 4.0_dp, 4.4375_dp, 4.5_dp, 5.0_dp, 7.0_dp]
   call get_environment_variable('MESA_DIR', mesa_dir)
   call const_init(mesa_dir, ierr); call math_init()
   call chem_init('isotopes.data', ierr)
   call eos_init(' ', .true., ierr); call kap_init(.true., ' ', ierr); call atm_init(.false., ierr)
   if (ierr /= 0) stop 'init failed'
   m = Msun; cgrav = standard_cgrav
   nq = 0; nbad = 0; nok = 0; nerr = 0
   do it = 1, size(tabs)
      do kt = 1, size(teffs)
         do kg = 1, size(loggs)
            teff = teffs(kt); logg = loggs(kg)
            r = safe_sqrt(cgrav*m/exp10(logg))
            l = pi*crad*clight*r*r*teff**4
            hint_force_i = 0; hint_force_j = 0
            call ev(o0, ierr)
            if (ierr /= 0) then
               nerr = nerr + 1; cycle
            end if
            nq = nq + 1
            do ia = 1, size(ivals)
               do ja = 0, 90
                  hint_force_i = ivals(ia); hint_force_j = ja
                  call ev(o, ierr)
                  if (ierr /= 0 .or. any(transfer(o, [0_8]) /= transfer(o0, [0_8]))) then
                     nbad = nbad + 1
                     write(*,'(a,i0,2f10.3,2i4,i3)') 'DIFF table teff logg i j ierr: ', tabs(it), teff, logg, &
                        ivals(ia), ja, ierr
                  else
                     nok = nok + 1
                  end if
               end do
            end do
         end do
      end do
   end do
   write(*,'(a,3(i0,1x),i0)') 'queries(in range) hint-trials-identical hint-trials-differing out-of-range: ', nq, nok, nbad, nerr
contains
   subroutine ev(out, ie)
      real(dp), intent(out) :: out(10)
      integer, intent(out) :: ie
      call atm_eval_table(l, r, m, cgrav, tabs(it), 0.02_dp, .false., teff, &
         out(1), out(2), out(3), out(4), out(5), out(6), out(7), out(8), out(9), out(10), ie)
   end subroutine ev
end program probe_force_hints
