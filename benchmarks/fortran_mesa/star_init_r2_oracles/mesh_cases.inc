! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 2: mesh_functions, adjust_mesh_support, mesh_plan, adjust_mesh,
!          mesh_adjust, and adjust_mesh_split_merge oracle cases.

subroutine emit_mesh_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_mesh_functions_and_support(u, mdir, rdir)
   call emit_mesh_plan_r2_cases(u, mdir, rdir)
   call emit_remesh_and_split_merge_cases(u, mdir, rdir)
end subroutine emit_mesh_cases

subroutine emit_mesh_functions_and_support(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, nfcns, nz, j, k, res_code
   character(len=32) :: gval_names(max_allowed_gvals)
   logical :: gval_is_xa(max_allowed_gvals), gval_is_logT(max_allowed_gvals)
   real(dp), pointer :: vals1(:), delta_gval_max(:)

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   nz = s% nz
   call set_rotation_flag(id, .true., ierr)
   if (ierr /= 0) stop 'set_rotation_flag failed in mesh_functions'
   call star_set_uniform_omega(id, 1.0e-5_dp, ierr)
   if (ierr /= 0) stop 'set_uniform_omega failed in mesh_functions'

   ! Enable mesh functions (convective_bdy omitted here to avoid upstream OOB #241 at col > 10; tested below with P_function only)
   s% convective_bdy_weight = 0.0_dp
   s% E_function_weight = 1.0_dp
   s% P_function_weight = 1.0_dp
   s% T_function1_weight = 1.0_dp
   s% T_function2_weight = 1.0_dp
   s% R_function_weight = 1.0_dp
   s% R_function2_weight = 1.0_dp
   s% R_function3_weight = 1.0_dp
   s% M_function_weight = 1.0_dp
   s% gradT_function_weight = 1.0_dp
   s% log_tau_function_weight = 1.0_dp
   s% log_kap_function_weight = 1.0_dp
   s% gam_function_weight = 1.0_dp
   s% omega_function_weight = 1.0_dp
   s% xa_function_species(1) = 'h1'
   s% xa_function_weight(1) = 1.0_dp
   s% xa_function_species(2) = 'he4'
   s% xa_function_weight(2) = 0.5_dp
   s% xa_function_species(3) = 'c12'
   s% xa_function_weight(3) = 0.25_dp

   nfcns = num_mesh_functions(s)
   write(u, '(A,I0,A,I0)') 'MF_COUNT' // char(9), nz, char(9), nfcns

   allocate(vals1(nz * nfcns), delta_gval_max(nz))
   call set_mesh_function_data(s, nfcns, gval_names, gval_is_xa, gval_is_logT, vals1, ierr)
   if (ierr /= 0) stop 'set_mesh_function_data failed'

   do j = 1, nfcns
      write(u, '(A,I0,A,A,A,I0,A,I0,A,A,A,A,A,A)') 'MF_COL' // char(9), j, char(9), trim(gval_names(j)), char(9), &
         merge(1, 0, gval_is_xa(j)), char(9), merge(1, 0, gval_is_logT(j)), char(9), &
         to_hex(vals1((j - 1) * nz + 1)), char(9), &
         to_hex(vals1((j - 1) * nz + nz / 2)), char(9), &
         to_hex(vals1((j - 1) * nz + nz))
   end do

   ! Also exercise get_gval_info + check_validity with dlog_eps_dlogP, dlogX_dlogP, Pgas_div_P_exponent
   s% mesh_Pgas_div_P_exponent = 0.5_dp
   s% mesh_dlog_pp_dlogP_extra = 0.2_dp
   s% mesh_dlog_cno_dlogP_extra = 0.2_dp
   s% mesh_logX_species(1) = 'h1'
   s% mesh_logX_min_for_extra(1) = -6.0_dp
   s% mesh_dlogX_dlogP_extra(1) = 0.3_dp
   s% mesh_dlogX_dlogP_full_on(1) = -3.0_dp
   s% mesh_dlogX_dlogP_full_off(1) = -4.0_dp

   call check_validity(s, ierr)
   write(u, '(A,I0)') 'M_VALID' // char(9), ierr

   call get_gval_info(s, delta_gval_max, vals1, nz, nfcns, gval_names, gval_is_xa, gval_is_logT, ierr)
   if (ierr /= 0) stop 'get_gval_info failed'
   do k = 1, nz
      if (k <= 5 .or. k >= nz - 4 .or. mod(k, 30) == 0) then
         write(u, '(A,I0,A,A,A,A,A,A)') 'M_GVAL' // char(9), k, char(9), &
            to_hex(delta_gval_max(k)), char(9), &
            to_hex(vals1(k)), char(9), &
            to_hex(vals1((nfcns - 1) * nz + k))
      end if
   end do

   deallocate(vals1, delta_gval_max)
   call free_star(id, ierr)

   ! Separate safe convective_bdy_weight case (column 2 <= 10, avoids upstream OOB #241)
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   nz = s% nz
   s% P_function_weight = 40.0_dp
   s% T_function1_weight = 0.0_dp
   s% xa_function_weight = 0.0_dp
   s% convective_bdy_weight = 1.0_dp
   nfcns = num_mesh_functions(s)
   allocate(vals1(nz * nfcns))
   call set_mesh_function_data(s, nfcns, gval_names, gval_is_xa, gval_is_logT, vals1, ierr)
   if (ierr /= 0) stop 'set_mesh_function_data cbdy failed'
   write(u, '(A,I0,A,A,A,A,A,A,A,A)') 'MF_CBDY' // char(9), nfcns, char(9), trim(gval_names(nfcns)), char(9), &
      to_hex(vals1((nfcns - 1) * nz + 1)), char(9), to_hex(vals1((nfcns - 1) * nz + nz / 2)), char(9), &
      to_hex(vals1((nfcns - 1) * nz + nz))
   deallocate(vals1)
   call free_star(id, ierr)
end subroutine emit_mesh_functions_and_support

subroutine emit_mesh_plan_r2_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, nz_old, max_allowed_nz, nz_new, k, nfcns, icase
   real(dp), pointer :: D_mix(:), xq_old(:), dq_old(:), gvals(:,:), delta_gval_max(:), xq_new(:), dq_new(:)
   logical, pointer :: do_not_split(:)
   integer, pointer :: which_gval(:), comes_from(:)
   character(len=32) :: gval_names(max_allowed_gvals)
   logical :: gval_is_xa(max_allowed_gvals), gval_is_logT(max_allowed_gvals)
   real(dp), pointer :: gvals1(:)
   logical :: ok_merge

   ! Exercise okay_to_merge = .true. (hits line 95/161 paths) and tight max_allowed_nz
   do icase = 1, 2
      call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
      nz_old = s% nz
      nfcns = num_mesh_functions(s)
      allocate(gvals1(nz_old * nfcns), delta_gval_max(nz_old))
      call get_gval_info(s, delta_gval_max, gvals1, nz_old, nfcns, gval_names, gval_is_xa, gval_is_logT, ierr)
      if (ierr /= 0) stop 'get_gval_info in mesh_plan failed'

      allocate(D_mix(nz_old), xq_old(nz_old), dq_old(nz_old), do_not_split(nz_old))
      allocate(gvals(nz_old, nfcns))
      gvals(1:nz_old, 1:nfcns) = reshape(gvals1, [nz_old, nfcns])
      D_mix(1:nz_old) = s% D_mix(1:nz_old)
      dq_old(1:nz_old) = s% dq(1:nz_old)
      xq_old(1) = 0.0_dp
      do k = 2, nz_old
         xq_old(k) = xq_old(k - 1) + dq_old(k - 1)
      end do
      do_not_split = .false.
      if (icase == 1) then
         ok_merge = .true.
         max_allowed_nz = 5000
         s% mesh_delta_coeff = 1.5_dp
         gvals = gvals * (1.0_dp / 1.5_dp)
      else
         ok_merge = .false.
         max_allowed_nz = nz_old + 40
         s% mesh_delta_coeff = 0.4_dp
         gvals = gvals * (1.0_dp / 0.4_dp)
      end if
      allocate(xq_new(nz_old + 50), dq_new(nz_old + 50), which_gval(nz_old + 50), comes_from(nz_old + 50))

      call do_mesh_plan( &
         s, nz_old, max_allowed_nz, ok_merge, D_mix, &
         nz_old, 1, xq_old, dq_old, &
         s% min_dq, s% max_dq, s% min_dq, s% mesh_max_allowed_ratio, &
         do_not_split, nfcns, gval_names, &
         gval_is_xa, gval_is_logT, gvals, &
         delta_gval_max, s% max_center_cell_dq, s% max_surface_cell_dq, s% min_surface_cell_dq, &
         20, 10, 10, &
         nz_new, xq_new, dq_new, which_gval, comes_from, ierr)

      write(u, '(A,I0,A,I0,A,I0,A,I0)') 'MP_HDR' // char(9), icase, char(9), ierr, char(9), nz_old, char(9), nz_new
      if (ierr == 0) then
         do k = 1, nz_new
            if (k <= 5 .or. k >= nz_new - 4 .or. mod(k, 30) == 0) then
               write(u, '(A,I0,A,I0,A,A,A,A,A,I0,A,I0)') 'MP_ROW' // char(9), icase, char(9), k, char(9), &
                  to_hex(xq_new(k)), char(9), to_hex(dq_new(k)), char(9), which_gval(k), char(9), comes_from(k)
            end if
         end do
      end if

      deallocate(gvals1, delta_gval_max, D_mix, xq_old, dq_old, do_not_split, gvals, xq_new, dq_new, which_gval, comes_from)
      call free_star(id, ierr)
   end do
end subroutine emit_mesh_plan_r2_cases

subroutine emit_remesh_and_split_merge_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, rc, k, nz_pre, nz_post
   real(dp) :: lnT_out, res_e

   ! 1. Standard remesh (split then merge) with rotation enabled
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   call set_rotation_flag(id, .true., ierr)
   if (ierr /= 0) stop 'set_rotation_flag failed in remesh'
   call star_set_uniform_omega(id, 1.0e-5_dp, ierr)
   if (ierr /= 0) stop 'set_uniform_omega failed in remesh'
   s% okay_to_remesh = .true.
   s% mesh_delta_coeff = 0.75_dp
   nz_pre = s% nz
   rc = remesh(s)
   nz_post = s% nz
   call set_vars(s, s% dt, ierr)
   if (ierr /= 0) stop 'post-remesh set_vars failed'
   write(u, '(A,I0,A,I0,A,I0)') 'RM_STD' // char(9), rc, char(9), nz_pre, char(9), nz_post
   do k = 1, nz_post
      if (k <= 5 .or. k >= nz_post - 4 .or. mod(k, 40) == 0) then
         write(u, '(A,I0,A,A,A,A,A,A,A,A,A,A)') 'RM_ZONE' // char(9), k, char(9), &
            to_hex(s% dq(k)), char(9), to_hex(s% lnd(k)), char(9), to_hex(s% lnT(k)), char(9), &
            to_hex(s% lnR(k)), char(9), to_hex(s% omega(k))
      end if
   end do

   ! Also test set_lnT_for_energy_with_tol directly on cell 10
   call set_lnT_for_energy_with_tol(s, 10, s% net_iso(ih1), s% net_iso(ihe3), s% net_iso(ihe4), &
      s% species, s% xa(:, 10), 1.0e-11_dp, s% rho(10), s% lnd(10)/ln10, s% energy(10), s% lnT(10), &
      lnT_out, res_e, ierr)
   write(u, '(A,I0,A,A,A,A)') 'MA_LNT' // char(9), ierr, char(9), to_hex(lnT_out), char(9), to_hex(res_e)
   call free_star(id, ierr)

   ! 2. Split-merge AMR (remesh_split_merge)
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   s% okay_to_remesh = .true.
   s% use_split_merge_amr = .true.
   s% split_merge_amr_MaxLong = 0.05_dp
   s% split_merge_amr_MaxShort = 200.0_dp
   s% split_merge_amr_max_iters = 10
   nz_pre = s% nz
   rc = remesh_split_merge(s)
   nz_post = s% nz
   call set_vars(s, s% dt, ierr)
   if (ierr /= 0) stop 'post-amr set_vars failed'
   write(u, '(A,I0,A,I0,A,I0)') 'RM_AMR' // char(9), rc, char(9), nz_pre, char(9), nz_post
   do k = 1, nz_post
      if (k <= 5 .or. k >= nz_post - 4 .or. mod(k, 40) == 0) then
         write(u, '(A,I0,A,A,A,A,A,A)') 'AMR_ZONE' // char(9), k, char(9), &
            to_hex(s% dq(k)), char(9), to_hex(s% lnd(k)), char(9), to_hex(s% lnT(k))
      end if
   end do
   call free_star(id, ierr)
end subroutine emit_remesh_and_split_merge_cases
