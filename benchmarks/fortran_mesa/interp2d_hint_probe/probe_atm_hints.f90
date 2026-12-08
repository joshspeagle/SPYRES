! SPDX-License-Identifier: GPL-3.0-or-later
! Hint probe for MESA 26.4.1 interp_2d herm2xy_db (bicub_db.f:2140,2160), #1410.
! Calls atm_eval_table the way atm does (photosphere table, WD tables) at Teff on and
! off table knots, then writes the (i,j) hints that herm2xy_db read on entry.
! Requires an OVERLAY libinterp_2d.a whose bicub_db records the hints (see Makefile);
! never link this against the pristine library.
program probe_atm_hints
   use atm_def, only: ATM_TABLE_PHOTOSPHERE, ATM_TABLE_WD_TAU_25, ATM_TABLE_TAU_100
   use atm_lib, only: atm_init, atm_eval_table
   use bicub_db, only: hint_dump_db
   use chem_lib, only: chem_init
   use const_def, only: dp, standard_cgrav, Msun, pi, crad, clight
   use const_lib, only: const_init
   use eos_lib, only: eos_init
   use kap_lib, only: kap_init
   use math_lib, only: math_init, exp10, safe_sqrt
   implicit none
   character(len=512) :: mesa_dir
   integer :: ierr, k, kk
   real(dp) :: cgrav, m, r, l, teff, logg
   real(dp) :: lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
   real(dp) :: lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap
   real(dp), parameter :: teffs(8) = [5500.0_dp, 5000.0_dp, 5500.0_dp, 6000.0_dp, 4000.0_dp, &
      5500.0_dp, 5250.0_dp, 5500.0_dp]
   real(dp), parameter :: loggs(4) = [4.0_dp, 4.5_dp, 4.4375_dp, 3.0_dp]

   call get_environment_variable('MESA_DIR', mesa_dir)
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   cgrav = standard_cgrav
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(' ', .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'
   call kap_init(.true., ' ', ierr)
   if (ierr /= 0) stop 'kap_init failed'
   call atm_init(.false., ierr)
   if (ierr /= 0) stop 'atm_init failed'
   m = 1.0_dp*Msun
   do kk = 1, size(loggs)
      do k = 1, size(teffs)
         teff = teffs(k)
         logg = loggs(kk)
         r = safe_sqrt(cgrav*m/exp10(logg))
         l = pi*crad*clight*r*r*teff*teff*teff*teff
         call atm_eval_table(l, r, m, cgrav, ATM_TABLE_PHOTOSPHERE, 0.02_dp, .false., teff, &
            lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
            lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, ierr)
         write(*,'(a,2f9.3,i4,2es24.16)') 'photosphere teff logg ierr lnT lnP', teff, logg, ierr, lnT, lnP
      end do
   end do
   call hint_dump_db()
end program probe_atm_hints
