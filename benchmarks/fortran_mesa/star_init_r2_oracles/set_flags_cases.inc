! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 6: set_flags oracle cases.

subroutine emit_set_flags_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   s% RSP2_remesh_when_load = .false.

   call set_v_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0,A,A)') 'SF_V_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_v, char(9), to_hex(s% xh(s% i_v, 1))
   call set_v_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_V_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_v

   call set_u_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0,A,A)') 'SF_U_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_u, char(9), to_hex(s% xh(s% i_u, 1))
   call set_u_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_U_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_u

   call set_RTI_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_RTI_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_alpha_RTI
   call set_RTI_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_RTI_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_alpha_RTI

   call set_w_div_wc_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_WWC_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_w_div_wc
   call set_w_div_wc_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_WWC_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_w_div_wc

   call set_j_rot_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_JROT_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_j_rot
   call set_j_rot_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_JROT_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_j_rot

   call set_D_omega_flag(id, .true., ierr)
   write(u, '(A,I0,A,L1)') 'SF_DOM_ON' // char(9), ierr, char(9), s% D_omega_flag
   call set_D_omega_flag(id, .false., ierr)
   write(u, '(A,I0,A,L1)') 'SF_DOM_OFF' // char(9), ierr, char(9), s% D_omega_flag

   call set_am_nu_rot_flag(id, .true., ierr)
   write(u, '(A,I0,A,L1)') 'SF_AMNU_ON' // char(9), ierr, char(9), s% am_nu_rot_flag
   call set_am_nu_rot_flag(id, .false., ierr)
   write(u, '(A,I0,A,L1)') 'SF_AMNU_OFF' // char(9), ierr, char(9), s% am_nu_rot_flag

   call set_rotation_flag(id, .true., ierr)
   write(u, '(A,I0,A,L1,A,A)') 'SF_ROT_ON' // char(9), ierr, char(9), s% rotation_flag, char(9), to_hex(s% omega(1))
   call set_rotation_flag(id, .false., ierr)
   write(u, '(A,I0,A,L1)') 'SF_ROT_OFF' // char(9), ierr, char(9), s% rotation_flag

   call set_RSP_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0,A,I0)') 'SF_RSP_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_Et_RSP, char(9), s% i_lum
   call set_RSP_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0,A,A)') 'SF_RSP_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_lum, char(9), to_hex(s% xh(s% i_lum, 1))

   s% have_mlt_vc = .true.
   s% okay_to_set_mlt_vc = .false.
   call set_RSP2_flag(id, .true., ierr)
   write(u, '(A,I0,A,I0,A,I0,A,A)') 'SF_RSP2_ON' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_w, char(9), to_hex(s% xh(s% i_w, 1))
   call set_RSP2_flag(id, .false., ierr)
   write(u, '(A,I0,A,I0,A,I0)') 'SF_RSP2_OFF' // char(9), ierr, char(9), s% nvar_hydro, char(9), s% i_w

   call free_star(id, ierr)
end subroutine emit_set_flags_cases
