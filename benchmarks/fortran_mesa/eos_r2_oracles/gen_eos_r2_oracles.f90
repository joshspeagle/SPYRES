! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_eos_r2_oracles
!
! Generates `mesa_26_4_1_eos_r2_oracles.tsv` directly from compiled upstream
! MESA 26.4.1 (`libeos.a`, `libmath.a` / CRMATH, `libauto_diff.a`) for Phase B
! Round 2-A (#1529, tracks #1100), closing remaining non-`oracle_exact` `eos`
! routines across wide parameter grids, every option toggle, every EOS table
! and cache path, namelist controls I/O, inverse solvers, and IEEE-754 edge
! inputs (+0, -0, +-tiny, +-huge, +-Inf, NaN).
!
! CLI:
!   gen_eos_r2_oracles <out_tsv> <scratch_io_dir>
! -----------------------------------------------------------------------------
module r2_other_hooks
   use const_def, only: dp
   use eos_def, only: nv, i_lnPgas, i_lnE, i_lnS
   implicit none
   logical :: force_other_ierr = .false.
   real(dp) :: hook_frac_override = 0.35d0

contains

   subroutine r2_other_eos_frac( &
         handle, species, chem_id, net_iso, xa, &
         Rho, logRho, T, logT, frac, dfrac_dlogRho, dfrac_dlogT, ierr)
      integer, intent(in) :: handle, species
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), intent(in) :: xa(:), Rho, logRho, T, logT
      real(dp), intent(out) :: frac, dfrac_dlogRho, dfrac_dlogT
      integer, intent(out) :: ierr
      ierr = 0
      frac = hook_frac_override
      dfrac_dlogRho = 0.02d0 * (logRho + 1.0d0)
      dfrac_dlogT = -0.015d0 * (logT - 5.0d0)
   end subroutine r2_other_eos_frac

   subroutine r2_other_eos_component( &
         handle, species, chem_id, net_iso, xa, &
         Rho, logRho, T, logT, res, d_dlnd, d_dlnT, d_dxa, ierr)
      integer, intent(in) :: handle, species
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), intent(in) :: xa(:), Rho, logRho, T, logT
      real(dp), intent(inout) :: res(:), d_dlnd(:), d_dlnT(:), d_dxa(:,:)
      integer, intent(out) :: ierr
      integer :: i, s
      if (force_other_ierr) then
         ierr = -17
         return
      end if
      ierr = 0
      do i = 1, nv
         res(i) = 1.5d0 + 0.05d0 * real(i, dp) + 0.01d0 * logRho
         d_dlnd(i) = 0.01d0 * real(i, dp)
         d_dlnT(i) = -0.02d0 * real(i, dp)
         do s = 1, species
            d_dxa(i, s) = 0.001d0 * real(i + s, dp) * xa(s)
         end do
      end do
      res(i_lnPgas) = 16.0d0 + logRho + logT
      res(i_lnE) = 30.0d0 + 0.5d0 * logT
      res(i_lnS) = 18.0d0 + 0.25d0 * logT - 0.1d0 * logRho
   end subroutine r2_other_eos_component

   subroutine r2_other_eos_results( &
         handle, species, chem_id, net_iso, xa, &
         Rho, logRho, T, logT, res, d_dlnd, d_dlnT, d_dxa, ierr)
      integer, intent(in) :: handle, species
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), intent(in) :: xa(:), Rho, logRho, T, logT
      real(dp), intent(inout) :: res(:), d_dlnd(:), d_dlnT(:), d_dxa(:,:)
      integer, intent(out) :: ierr
      ierr = 0
      res(1) = res(1) + 0.125d0
      d_dlnd(1) = d_dlnd(1) - 0.0625d0
      d_dlnT(1) = d_dlnT(1) + 0.03125d0
      if (species >= 1) d_dxa(1, 1) = d_dxa(1, 1) + 0.0078125d0
   end subroutine r2_other_eos_results

end module r2_other_hooks


program gen_eos_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
   use auto_diff
   use const_def, only: dp, arg_not_provided, ln10, crad, kerg, amu, avo
   use const_lib, only: const_init
   use math_lib, only: MATH_BACKEND, math_init, exp, exp10, log, log10
   use chem_def, only: num_chem_isos
   use chem_lib, only: chem_init, chem_shutdown, chem_get_iso_id, basic_composition_info
   use eos_def
   use eos_lib
   use eos_initialize, only: Init_eos
   use eos_ctrls_io, only: read_namelist, write_namelist, get_eos_controls, set_eos_controls
   use helm_alloc, only: alloc_helm_table, read_helm_table, setup_td_deltas, free_helm_table
   use helm, only: helmeos2, helmeos2aux
   use eos_helm_eval, only: Get_HELMEOS_Results, get_helm_for_eosdt, do_convert_helm_results
   use gauss_fermi, only: dfermi
   use create_EXCOR7_table, only: do_create_EXCOR7_table
   use create_FSCRliq8_table, only: do_create_FSCRliq8_table
   use pc_support, only: get_FITION9, get_EXCOR7, get_FSCRliq8
   use pc_eos, only: MELANGE9, EOSFI8, ANHARM8, ELECT11, ELECT11a, SOMMERF, &
      SUBFERMJ, BLIN9, BLIN9a, BLIN9c, CHEMFIT, CHEMFIT7
   use eospc_eval, only: Get_PC_alfa, Get_PC_Results, get_PC_for_eosdt
   use eoscms_eval, only: eosCMS_X_Info, eosCMS_X_data, eosCMS_X_loaded, CMS_num_Xs, &
      CMS_Xvals, eosCMS_init, Get_CMS_alfa, include_radiation, eval_eosCMS_fixed_X, &
      load_eosCMS_table, get_CMS_for_eosdt, locate_logRho, cms_locate_logT => locate_logT
   use eosdt_load_tables, only: check_for_error_in_eosDT_data, load_single_eosDT_table_by_id, &
      Get_eosDT_Table_Filenames, Load1_eosDT_Table, Make_XEoS_Interpolation_Data, Read_EoS_Cache
   use eosdt_eval, only: Test_one_eosDT_component, get_other_for_eosdt, get_level0_for_eosdt, &
      get_level1_for_eosdt, get_level2_for_eosdt, get_level3_for_eosdt, get_level4_for_eosdt, &
      get_level5_for_eosdt, get_level6_for_eosdt, get_opal_scvh_alfa_and_partials, &
      combine_for_eosdt, Get1_eosdt_Results, Get1_eosdt_for_X, Get1_eosdt_XTable_Results, &
      do_safe_get_Rho_T, Get_FreeEOS_alfa, get_HELM_alfa, Locate_logQ, Locate_logT, get_Rho, get_T
   use eospt_eval, only: Get_eosPT_Results, Get_PT_Results_using_DT, get_PT_args, &
      pt_get_T => get_T, pt_get_Pgas => get_Pgas, do_safe_get_Pgas_T
   use skye, only: Get_Skye_EOS_Results, get_Skye_for_eosdt, Get_Skye_alfa, Get_Skye_alfa_simple
   use skye_coulomb, only: nonideal_corrections
   use skye_coulomb_solid, only: ocp_solid_anharmonic_free_energy, ocp_solid_harmonic_free_energy, &
      safe_exp, safe_tanh, deltaG_Ogata93, deltaG_PC13, &
      ocp_solid_screening_free_energy_correction, solid_mixing_rule_correction
   use skye_ideal, only: compute_F_ideal_ion, compute_xne, compute_ideal_ele
   use skye_thermodynamics, only: thermodynamics_from_free_energy, compute_derived_quantities
   use ideal, only: get_ideal_eos_results, get_ideal_for_eosdt
   use utils_lib, only: alloc_iounit, free_iounit
   use r2_other_hooks
   implicit none

   character(len=512) :: mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver, fflags_str
   integer :: u, ierr, h_base
   real(dp) :: qnan, pinf, ninf, neg0, dtiny, dhuge

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'

   out_path = ''
   scratch_dir = ''
   if (command_argument_count() >= 1) call get_command_argument(1, out_path)
   if (command_argument_count() >= 2) call get_command_argument(2, scratch_dir)
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_eos_r2_oracles.tsv'
   if (len_trim(scratch_dir) == 0) scratch_dir = 'build/scratch_io'

   qnan = ieee_value(0.0d0, ieee_quiet_nan)
   pinf = ieee_value(0.0d0, ieee_positive_inf)
   ninf = ieee_value(0.0d0, ieee_negative_inf)
   neg0 = -0.0d0
   dtiny = tiny(1.0d0)
   dhuge = huge(1.0d0)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(' ', .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'
   h_base = alloc_eos_handle(ierr)
   if (ierr /= 0) stop 'alloc_eos_handle failed'

   mesa_ver = 'unknown'
   open(newunit=u, file=trim(mesa_dir)//'/data/version_number', status='old', action='read', iostat=ierr)
   if (ierr == 0) then
      read(u, '(A)', iostat=ierr) mesa_ver
      close(u)
   end if

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# MESA 26.4.1 EOS Round 2-A Oracle Reference Vectors (#1529)'
   write(u, '(A)') '# mesa_version='//trim(adjustl(mesa_ver))// &
      ' math_backend='//trim(adjustl(MATH_BACKEND))// &
      ' sdk_version='//trim(adjustl(sdk_ver))
   write(u, '(A)') '# compiler='//trim(adjustl(f90_compiler_version()))
   write(u, '(A)') '# fflags='//trim(adjustl(fflags_str))
   write(u, '(A)') 'section'//char(9)//'case_id'//char(9)//'field'//char(9)// &
      'ierr'//char(9)//'hex0'//char(9)//'hex1'//char(9)//'hex2'//char(9)//'text'

   call emit_init_def_pre(u, h_base)
   call emit_ctrls(u, scratch_dir)
   call emit_helm(u, mesa_dir, scratch_dir)
   call emit_fermi(u)
   call emit_pc_tables(u, scratch_dir)
   call emit_pc_eos(u, h_base)
   call emit_cms(u, h_base)
   call emit_skye(u, h_base)
   call emit_dt_tables(u, h_base, mesa_dir)
   call emit_init_def_post(u)
   call emit_dt_cascade_other(u)
   call emit_inverse_pt(u, h_base)

   close(u)
   call free_eos_handle(h_base)
   call eos_shutdown()
   call chem_shutdown()

contains

   character(len=16) function hex_u64(x)
      real(dp), intent(in) :: x
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(hex_u64, '(Z16.16)') bits
   end function hex_u64

   character(len=16) function hex_i64(i)
      integer, intent(in) :: i
      integer(int64) :: bits
      bits = int(i, int64)
      write(hex_i64, '(Z16.16)') bits
   end function hex_i64

   subroutine emit_hex3(unit_no, sec, cid, fld, ierr_val, a, b, c)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: sec, cid, fld
      real(dp), intent(in) :: a, b, c
      write(unit_no, '(A,A,A,A,A,A,I0,A,A,A,A,A,A,A,A)') &
         trim(sec), char(9), trim(cid), char(9), trim(fld), char(9), ierr_val, char(9), &
         hex_u64(a), char(9), hex_u64(b), char(9), hex_u64(c), char(9), '-'
   end subroutine emit_hex3

   subroutine emit_int3(unit_no, sec, cid, fld, ierr_val, a, b, c)
      integer, intent(in) :: unit_no, ierr_val, a, b, c
      character(len=*), intent(in) :: sec, cid, fld
      write(unit_no, '(A,A,A,A,A,A,I0,A,A,A,A,A,A,A,A)') &
         trim(sec), char(9), trim(cid), char(9), trim(fld), char(9), ierr_val, char(9), &
         hex_i64(a), char(9), hex_i64(b), char(9), hex_i64(c), char(9), '-'
   end subroutine emit_int3

   subroutine emit_str(unit_no, sec, cid, fld, ierr_val, txt)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: sec, cid, fld, txt
      write(unit_no, '(A,A,A,A,A,A,I0,A,A,A,A,A,A,A,A)') &
         trim(sec), char(9), trim(cid), char(9), trim(fld), char(9), ierr_val, char(9), &
         '0000000000000000', char(9), '0000000000000000', char(9), '0000000000000000', &
         char(9), trim(txt)
   end subroutine emit_str

   subroutine emit_ad1(unit_no, sec, cid, fld, ierr_val, ad)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: sec, cid, fld
      type(auto_diff_real_2var_order1), intent(in) :: ad
      call emit_hex3(unit_no, sec, cid, fld, ierr_val, ad% val, ad% d1val1, ad% d1val2)
   end subroutine emit_ad1

   subroutine emit_ad3(unit_no, sec, cid, pfx, ierr_val, ad)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: sec, cid, pfx
      type(auto_diff_real_2var_order3), intent(in) :: ad
      call emit_hex3(unit_no, sec, cid, trim(pfx)//'_0', ierr_val, ad% val, ad% d1val1, ad% d1val2)
      call emit_hex3(unit_no, sec, cid, trim(pfx)//'_1', ierr_val, ad% d2val1, ad% d1val1_d1val2, ad% d2val2)
      call emit_hex3(unit_no, sec, cid, trim(pfx)//'_2', ierr_val, ad% d3val1, ad% d2val1_d1val2, ad% d1val1_d2val2)
      call emit_hex3(unit_no, sec, cid, trim(pfx)//'_3', ierr_val, ad% d3val2, 0.0d0, 0.0d0)
   end subroutine emit_ad3

   subroutine emit_res26(unit_no, sec, cid, ierr_val, skip_val, res, d_dlnd, d_dlnT, species, d_dxa)
      integer, intent(in) :: unit_no, ierr_val, species
      logical, intent(in) :: skip_val
      character(len=*), intent(in) :: sec, cid
      real(dp), intent(in) :: res(:), d_dlnd(:), d_dlnT(:), d_dxa(:,:)
      character(len=16) :: fnm
      integer :: i, s, sk
      sk = 0
      if (skip_val) sk = 1
      call emit_int3(unit_no, sec, cid, 'skip', ierr_val, sk, species, 0)
      do i = 1, nv
         write(fnm, '("ch", I2.2)') i
         call emit_hex3(unit_no, sec, cid, trim(fnm), ierr_val, res(i), d_dlnd(i), d_dlnT(i))
      end do
      if (species > 0) then
         do s = 1, species
            write(fnm, '("dxa_s", I0)') s
            if (size(d_dxa, 1) >= i_lnS) then
               call emit_hex3(unit_no, sec, cid, trim(fnm), ierr_val, &
                  d_dxa(i_lnPgas, s), d_dxa(i_lnE, s), d_dxa(i_lnS, s))
            else
               call emit_hex3(unit_no, sec, cid, trim(fnm), ierr_val, &
                  d_dxa(i_lnPgas, s), d_dxa(i_lnE, s), 0.0d0)
            end if
         end do
      end if
   end subroutine emit_res26

   subroutine setup_comp(names, weights, species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      character(len=*), intent(in) :: names(:)
      real(dp), intent(in) :: weights(:)
      integer, intent(out) :: species
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable, intent(out) :: xa(:)
      real(dp), intent(out) :: X, Y, Z, abar, zbar
      integer :: i
      real(dp) :: z2bar, z53bar, ye, mass_corr, sumx
      species = size(names)
      allocate(chem_id(species), net_iso(num_chem_isos), xa(species))
      net_iso = 0
      do i = 1, species
         chem_id(i) = chem_get_iso_id(trim(names(i)))
         if (chem_id(i) <= 0) stop 'unknown isotope name'
         net_iso(chem_id(i)) = i
         xa(i) = weights(i)
      end do
      call basic_composition_info(species, chem_id, xa, X, Y, Z, abar, zbar, z2bar, z53bar, ye, mass_corr, sumx)
   end subroutine setup_comp

   subroutine emit_init_def_pre(unit_no, handle)
      integer, intent(in) :: unit_no, handle
      integer :: ndt, nfr, iz, ix, i, ierr_l
      character(len=16) :: fld
      character(len=128) :: val_str
      call Init_eos(' ', .true., ierr_l)  ! idempotent no-op when already initialized
      call num_eos_files_loaded(ndt, nfr)
      call emit_int3(unit_no, 'INIT_DEF', 'pre_init', 'flags', ierr_l, &
         merge(1, 0, eos_root_is_initialized), merge(1, 0, use_cache_for_eos), ndt + nfr)
      call emit_int3(unit_no, 'INIT_DEF', 'pre_init', 'loaded_counts', 0, ndt, nfr, handle)
      call emit_int3(unit_no, 'INIT_DEF', 'pre_init', 'dt_nzs', 0, eosDT_XZ_struct% nZs, FreeEOS_XZ_struct% nZs, 0)
      do iz = 1, eosDT_XZ_struct% nZs
         write(fld, '("dt_z_", I2.2)') iz
         call emit_hex3(unit_no, 'INIT_DEF', 'dt_grid', trim(fld), 0, &
            eosDT_XZ_struct% Zs(iz), real(eosDT_XZ_struct% nXs_for_Z(iz), dp), 0.0d0)
         do ix = 1, eosDT_XZ_struct% nXs_for_Z(iz)
            write(fld, '("dt_x_", I2.2, "_", I2.2)') iz, ix
            call emit_hex3(unit_no, 'INIT_DEF', 'dt_grid', trim(fld), 0, eosDT_XZ_struct% Xs_for_Z(ix, iz), 0.0d0, 0.0d0)
         end do
      end do
      do iz = 1, FreeEOS_XZ_struct% nZs
         write(fld, '("fr_z_", I2.2)') iz
         call emit_hex3(unit_no, 'INIT_DEF', 'free_grid', trim(fld), 0, &
            FreeEOS_XZ_struct% Zs(iz), real(FreeEOS_XZ_struct% nXs_for_Z(iz), dp), 0.0d0)
         do ix = 1, FreeEOS_XZ_struct% nXs_for_Z(iz)
            write(fld, '("fr_x_", I2.2, "_", I2.2)') iz, ix
            call emit_hex3(unit_no, 'INIT_DEF', 'free_grid', trim(fld), 0, FreeEOS_XZ_struct% Xs_for_Z(ix, iz), 0.0d0, 0.0d0)
         end do
      end do
      do i = 1, nv
         write(fld, '("rname_", I2.2)') i
         call emit_str(unit_no, 'INIT_DEF', 'names', trim(fld), 0, trim(eosDT_result_names(i)))
      end do
      call eos_set_control_namelist(handle, 'use_PC', '.true.', ierr_l)
      val_str = ''
      call eos_get_control_namelist(handle, 'use_PC', val_str, ierr_l)
      call emit_str(unit_no, 'INIT_DEF', 'ctrl_wrap_pc', 'val', ierr_l, adjustl(val_str))
      call eos_set_control_namelist(handle, 'logQ_max_OPAL_SCVH', '5.125d0', ierr_l)
      val_str = ''
      call eos_get_control_namelist(handle, 'logQ_max_OPAL_SCVH', val_str, ierr_l)
      call emit_str(unit_no, 'INIT_DEF', 'ctrl_wrap_logq', 'val', ierr_l, adjustl(val_str))
      call eos_set_control_namelist(handle, 'use_PC', '.false.', ierr_l)
      call eos_set_control_namelist(handle, 'logQ_max_OPAL_SCVH', '5.3d0', ierr_l)
      val_str = ''
      call eos_get_control_namelist(0, 'use_PC', val_str, ierr_l)
      call emit_int3(unit_no, 'INIT_DEF', 'bad_handle_get', 'ierr', ierr_l, 0, 0, 0)
      call eos_set_control_namelist(0, 'use_PC', '.true.', ierr_l)
      call emit_int3(unit_no, 'INIT_DEF', 'bad_handle_set', 'ierr', ierr_l, 0, 0, 0)
   end subroutine emit_init_def_pre

   subroutine emit_init_def_post(unit_no)
      integer, intent(in) :: unit_no
      integer :: ndt, nfr
      call num_eos_files_loaded(ndt, nfr)
      call emit_int3(unit_no, 'INIT_DEF', 'post_load', 'loaded_counts', 0, ndt, nfr, 0)
   end subroutine emit_init_def_post

   subroutine emit_ctrls_snapshot(unit_no, cid, h, ierr_in)
      integer, intent(in) :: unit_no, h, ierr_in
      character(len=*), intent(in) :: cid
      type(EoS_General_Info), pointer :: rq
      integer :: ie
      call get_eos_ptr(h, rq, ie)
      if (ie /= 0) stop 'get_eos_ptr failed in emit_ctrls_snapshot'
      call emit_int3(unit_no, 'CTRLS', cid, 'bools_main', ierr_in, &
         merge(1, 0, rq% use_CMS) + 2*merge(1, 0, rq% use_Skye) + 4*merge(1, 0, rq% use_PC), &
         merge(1, 0, rq% use_FreeEOS) + 2*merge(1, 0, rq% use_OPAL_SCVH) + 4*merge(1, 0, rq% include_radiation), &
         merge(1, 0, rq% CMS_use_fixed_composition) + 2*merge(1, 0, rq% PC_use_Gamma_limit_instead_of_T) + &
         4*merge(1, 0, rq% Skye_use_ion_offsets) + 8*merge(1, 0, rq% eosDT_use_linear_interp_for_X))
      call emit_int3(unit_no, 'CTRLS', cid, 'ints_main', ierr_in, &
         rq% CMS_fixed_composition_index, rq% eos_integer_ctrl(2), &
         merge(1, 0, rq% eos_logical_ctrl(3)))
      call emit_hex3(unit_no, 'CTRLS', cid, 'reals_1', ierr_in, &
         rq% logQ_max_FreeEOS_hi, rq% tiny_fuzz, rq% Gamma_e_all_HELM)
      call emit_hex3(unit_no, 'CTRLS', cid, 'reals_2', ierr_in, &
         rq% eos_ctrl(1), rq% eos_ctrl(2), rq% Z_all_HELM)
      call emit_str(unit_no, 'CTRLS', cid, 'skye_mix_rule', ierr_in, trim(rq% Skye_solid_mixing_rule))
      call emit_str(unit_no, 'CTRLS', cid, 'dt_prefix', ierr_in, trim(rq% eosDT_file_prefix))
      call emit_str(unit_no, 'CTRLS', cid, 'char_ctrl4', ierr_in, trim(rq% eos_character_ctrl(4)))
      call emit_str(unit_no, 'CTRLS', cid, 'free_sfx13', ierr_in, trim(rq% suffix_for_FreeEOS_Z(13)))
   end subroutine emit_ctrls_snapshot

   subroutine emit_ctrls(unit_no, sdir)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: sdir
      character(len=512) :: f_main, f_extra, f_written, f_missing
      integer :: h1, h2, h3, io_nml, ie
      character(len=128) :: val_str
      type(EoS_General_Info), pointer :: rq

      f_main = trim(sdir)//'/inlist_r2_main'
      f_extra = trim(sdir)//'/inlist_r2_extra'
      f_written = trim(sdir)//'/written_eos.nml'
      f_missing = trim(sdir)//'/no_such_inlist.nml'

      open(newunit=io_nml, file=trim(f_extra), status='replace', action='write')
      write(io_nml, '(A)') '&eos'
      write(io_nml, '(A)') '  use_Skye = .false.'
      write(io_nml, '(A)') '  tiny_fuzz = 1.0d-8'
      write(io_nml, '(A)') '  Skye_use_ion_offsets = .false.'
      write(io_nml, '(A)') '  include_radiation = .false.'
      write(io_nml, '(A)') '  eosDT_use_linear_interp_for_X = .true.'
      write(io_nml, '(A)') '  eos_ctrl(2) = -0.5d0'
      write(io_nml, '(A)') '/'
      close(io_nml)

      open(newunit=io_nml, file=trim(f_main), status='replace', action='write')
      write(io_nml, '(A)') '&eos'
      write(io_nml, '(A)') '  use_PC = .true.'
      write(io_nml, '(A)') '  use_CMS = .true.'
      write(io_nml, '(A)') '  CMS_use_fixed_composition = .true.'
      write(io_nml, '(A)') '  CMS_fixed_composition_index = 4'
      write(io_nml, '(A)') '  PC_use_Gamma_limit_instead_of_T = .false.'
      write(io_nml, '(A)') "  Skye_solid_mixing_rule = 'Ogata'"
      write(io_nml, '(A)') "  eosDT_file_prefix = 'mesa'"
      write(io_nml, '(A)') '  eos_ctrl(1) = 1.25d-3'
      write(io_nml, '(A)') '  eos_integer_ctrl(2) = -7'
      write(io_nml, '(A)') '  eos_logical_ctrl(3) = .true.'
      write(io_nml, '(A)') "  eos_character_ctrl(4) = 'r2_tag'"
      write(io_nml, '(A)') "  suffix_for_FreeEOS_Z(13) = '_CO'"
      write(io_nml, '(A)') '  logQ_max_FreeEOS_hi = 5.25d0'
      write(io_nml, '(A)') '  log_Gamma_e_all_HELM = -2.25d0'
      write(io_nml, '(A)') '  read_extra_eos_inlist(1) = .true.'
      write(io_nml, '(A)') "  extra_eos_inlist_name(1) = '"//trim(f_extra)//"'"
      write(io_nml, '(A)') '/'
      close(io_nml)

      h1 = alloc_eos_handle(ie)
      call read_namelist(h1, trim(f_main), ie)
      call emit_ctrls_snapshot(unit_no, 'after_read_nested', h1, ie)

      call get_eos_ptr(h1, rq, ie)
      call set_eos_controls(rq, 'use_PC', '.false.', ie)
      call set_eos_controls(rq, 'logQ_max_FreeEOS_hi', '4.875d0', ie)
      call set_eos_controls(rq, 'Skye_solid_mixing_rule', "'PC'", ie)
      call set_eos_controls(rq, 'eos_ctrl(1)', '3.5d0', ie)
      call emit_ctrls_snapshot(unit_no, 'after_set_ctrls', h1, ie)

      val_str = ''
      call get_eos_controls(rq, 'use_PC', val_str, ie)
      call emit_str(unit_no, 'CTRLS', 'get_bool', 'use_PC', ie, adjustl(val_str))
      val_str = ''
      call get_eos_controls(rq, 'Skye_solid_mixing_rule', val_str, ie)
      call emit_str(unit_no, 'CTRLS', 'get_str', 'skye_mix', ie, adjustl(val_str))
      val_str = ''
      call get_eos_controls(rq, 'logQ_max_FreeEOS_hi', val_str, ie)
      call emit_str(unit_no, 'CTRLS', 'get_real', 'logq_hi', ie, adjustl(val_str))
      val_str = ''
      call get_eos_controls(rq, 'nonexistent_r2_key', val_str, ie)
      call emit_int3(unit_no, 'CTRLS', 'get_bad_key', 'ierr', ie, 0, 0, 0)

      call write_namelist(h1, trim(f_written), ie)
      call emit_int3(unit_no, 'CTRLS', 'write_nml', 'ierr', ie, 0, 0, 0)

      h2 = alloc_eos_handle(ie)
      call read_namelist(h2, trim(f_written), ie)
      call emit_ctrls_snapshot(unit_no, 'roundtrip_read', h2, ie)

      h3 = alloc_eos_handle(ie)
      call read_namelist(h3, trim(f_missing), ie)
      call emit_ctrls_snapshot(unit_no, 'missing_lvl1_default', h3, ie)

      call free_eos_handle(h1)
      call free_eos_handle(h2)
      call free_eos_handle(h3)
   end subroutine emit_ctrls

   subroutine emit_helm(unit_no, mdir, sdir)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: mdir, sdir
      type(Helm_Table), pointer :: ht_custom
      character(len=512) :: helm_ddir, helm_cdir, helm_tcdir
      real(dp) :: helm_res(num_helm_results)
      real(dp) :: res(nv), d_dlnd(nv), d_dlnT(nv), d_dabar(nv), d_dzbar(nv)
      real(dp), allocatable :: d_dxa(:,:)
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable :: xa(:)
      integer :: species, i, j, ie, idx_t, idx_d, k
      real(dp) :: X, Y, Z, abar, zbar, lgt, lgr, temp, rho
      logical :: skip, off_table
      type(EoS_General_Info), pointer :: rq
      integer, parameter :: npts = 15
      real(dp) :: lgt_arr(npts), lgr_arr(npts), ab_arr(npts), zb_arr(npts)
      logical :: rad_arr(npts), ep_arr(npts)
      real(dp) :: ccut_arr(npts)

      helm_ddir = trim(mdir)//'/data/eosDT_data'
      helm_cdir = trim(sdir)//'/helm_cache'
      helm_tcdir = trim(sdir)//'/helm_tcache'
      call mkdir_p_compat(helm_cdir)
      call alloc_helm_table(ht_custom, 2701, 1001, ie)
      call read_helm_table(ht_custom, helm_ddir, helm_cdir, helm_tcdir, .true., ie)
      call emit_int3(unit_no, 'HELM_TBL', 'cold_read', 'dims', ie, &
         ht_custom% imax, ht_custom% jmax, merge(1, 0, ht_custom% with_coulomb_corrections))
      call emit_hex3(unit_no, 'HELM_TBL', 'bounds', 'tlo_thi_dlo', 0, &
         ht_custom% templo, ht_custom% temphi, ht_custom% denlo)
      call emit_hex3(unit_no, 'HELM_TBL', 'bounds', 'dhi_ltstp_ldstp', 0, &
         ht_custom% denhi, ht_custom% logtstp, ht_custom% logdstp)
      ! Check setup_td_deltas arrays and vertices at corners + interior
      do k = 1, 5
         idx_d = 1 + (k - 1) * 600
         idx_t = 1 + (k - 1) * 240
         call emit_hex3(unit_no, 'HELM_TBL', 'td_deltas_'//char(48+k), 'd_t_dd', 0, &
            ht_custom% d(idx_d), ht_custom% t(idx_t), ht_custom% dd_sav(idx_d))
         call emit_hex3(unit_no, 'HELM_TBL', 'td_deltas_'//char(48+k), 'dt_dti_ddi', 0, &
            ht_custom% dt_sav(idx_t), ht_custom% dti_sav(idx_t), ht_custom% ddi_sav(idx_d))
         call emit_hex3(unit_no, 'HELM_TBL', 'td_deltas_'//char(48+k), 'dt3i_dd3i_f', 0, &
            ht_custom% dt3i_sav(idx_t), ht_custom% dd3i_sav(idx_d), ht_custom% f(idx_d, idx_t))
         call emit_hex3(unit_no, 'HELM_TBL', 'td_deltas_'//char(48+k), 'dpdf_ef_xf', 0, &
            ht_custom% dpdf(idx_d, idx_t), ht_custom% ef(idx_d, idx_t), ht_custom% xf(idx_d, idx_t))
      end do
      call free_helm_table(ht_custom)
      ! Re-read from warm cache
      call alloc_helm_table(ht_custom, 2701, 1001, ie)
      call read_helm_table(ht_custom, helm_ddir, helm_cdir, helm_tcdir, .true., ie)
      call emit_hex3(unit_no, 'HELM_TBL', 'warm_cache', 'node_mid', ie, &
         ht_custom% f(1351, 501), ht_custom% dt_sav(501), ht_custom% dd_sav(1351))
      call free_helm_table(ht_custom)

      lgt_arr = [3.1d0, 4.0d0, 5.5d0, 6.2d0, 4.0d0, 7.5d0, 9.5d0, 12.2d0, 6.0d0, 6.0d0, &
                 2.5d0, 13.5d0, 7.0d0, 7.0d0, 6.0d0]
      lgr_arr = [-10.0d0, -6.0d0, 0.0d0, 3.0d0, 4.0d0, -2.0d0, 6.0d0, 9.0d0, 2.0d0, 2.0d0, &
                 0.0d0, 0.0d0, -13.0d0, 16.0d0, 1.0d0]
      ab_arr  = [1.29d0, 1.29d0, 4.0d0, 12.0d0, 16.0d0, 1.29d0, 13.7d0, 28.0d0, 4.0d0, 4.0d0, &
                 1.29d0, 1.29d0, 1.29d0, 1.29d0, -1.0d0]
      zb_arr  = [1.10d0, 1.10d0, 2.0d0, 6.0d0, 8.0d0, 1.10d0, 6.8d0, 14.0d0, 0.0d0, 2.0d0, &
                 1.10d0, 1.10d0, 1.10d0, 1.10d0, 1.0d0]
      rad_arr = [.true., .false., .true., .true., .false., .true., .true., .true., .true., .false., &
                 .true., .true., .true., .true., .true.]
      ep_arr  = [.true., .true., .true., .true., .true., .true., .true., .false., .false., .true., &
                 .true., .true., .true., .true., .true.]
      ccut_arr = [-1.0d0, -1.0d0, -1.0d0, 1.0d9, -1.0d0, -1.0d0, -1.0d0, -1.0d0, -1.0d0, 1.0d4, &
                  -1.0d0, -1.0d0, -1.0d0, -1.0d0, -1.0d0]

      call setup_comp(['h1 ', 'he4', 'c12', 'o16'], [0.70d0, 0.28d0, 0.01d0, 0.01d0], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))
      call get_eos_ptr(h_base, rq, ie)

      do i = 1, npts
         lgt = lgt_arr(i); lgr = lgr_arr(i)
         temp = exp10(lgt); rho = exp10(lgr)
         helm_res = 0.0d0
         ie = 0; off_table = .false.
         call helmeos2aux( &
            temp, lgt, rho, lgr, ab_arr(i), zb_arr(i), &
            ccut_arr(i), ccut_arr(i), helm_res, .false., rad_arr(i), &
            (.not. ep_arr(i)), off_table, ie)
         call emit_hex3(unit_no, 'HELM_AUX', 'pt_'//char(96+i), 'core', ie, &
            helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))
         call emit_hex3(unit_no, 'HELM_AUX', 'pt_'//char(96+i), 'gas_rad', ie, &
            helm_res(h_pgas), helm_res(h_egas), helm_res(h_sgas))
         call emit_hex3(unit_no, 'HELM_AUX', 'pt_'//char(96+i), 'der_gam', ie, &
            helm_res(h_gam1), helm_res(h_nabad), helm_res(h_plasg))
         call emit_hex3(unit_no, 'HELM_AUX', 'pt_'//char(96+i), 'ele_xne', ie, &
            helm_res(h_etaele), helm_res(h_xne), helm_res(h_crp))

         if (ie == 0 .and. .not. off_table) then
            res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dabar = 0.0d0; d_dzbar = 0.0d0
            call do_convert_helm_results( &
               helm_res, Z, ab_arr(i), zb_arr(i), rho, temp, res, &
               d_dlnd, d_dlnT, d_dabar, d_dzbar, ie)
            call emit_res26(unit_no, 'HELM_CONV', 'pt_'//char(96+i), ie, .false., res, d_dlnd, d_dlnT, 0, d_dxa)
            call emit_hex3(unit_no, 'HELM_CONV', 'pt_'//char(96+i), 'dab_dzb', ie, &
               d_dabar(i_lnPgas), d_dzbar(i_lnPgas), d_dzbar(i_lnE))
         end if

         rq% coulomb_temp_cut_HELM = ccut_arr(i)
         rq% coulomb_den_cut_HELM = ccut_arr(i)
         rq% include_radiation = rad_arr(i)
         rq% include_elec_pos = ep_arr(i)
         res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dabar = 0.0d0; d_dzbar = 0.0d0
         helm_res = 0.0d0; off_table = .false.
         call Get_HELMEOS_Results( &
            rq, Z, ab_arr(i), zb_arr(i), rho, lgr, temp, lgt, &
            res, d_dlnd, d_dlnT, d_dabar, d_dzbar, helm_res, off_table, ie)
         call emit_res26(unit_no, 'HELM_RES', 'pt_'//char(96+i), ie, off_table, res, d_dlnd, d_dlnT, 0, d_dxa)

         res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dxa = 0.0d0
         skip = .false.
         call get_helm_for_eosdt( &
            h_base, .false., Z, X, ab_arr(i), zb_arr(i), &
            species, chem_id, net_iso, xa, rho, lgr, temp, lgt, 1.0d0, &
            res, d_dlnd, d_dlnT, d_dxa, skip, ie)
         call emit_res26(unit_no, 'HELM_DT', 'pt_'//char(96+i), ie, skip, res, d_dlnd, d_dlnT, species, d_dxa)
      end do

      ! Direct eos_lib HELM wrapper parity (helmeos2_eval, eos_get_helm_results, eos_convert_helm_results)
      lgt = 6.2d0; lgr = 3.0d0; temp = exp10(lgt); rho = exp10(lgr)
      helm_res = 0.0d0; off_table = .false.; ie = 0
      call helmeos2_eval(temp, lgt, rho, lgr, 12.0d0, 6.0d0, -1.0d0, -1.0d0, &
         helm_res, .false., .true., .true., off_table, ie)
      call emit_hex3(unit_no, 'HELM_AUX', 'lib_eval', 'core', ie, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))
      res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dabar = 0.0d0; d_dzbar = 0.0d0
      call eos_convert_helm_results(helm_res, Z, X, 12.0d0, 6.0d0, rho, temp, .false., &
         res, d_dlnd, d_dlnT, d_dabar, d_dzbar, ie)
      call emit_res26(unit_no, 'HELM_CONV', 'lib_conv', ie, .false., res, d_dlnd, d_dlnT, 0, d_dxa)
      helm_res = 0.0d0; ie = 0
      call eos_get_helm_results(X, 12.0d0, 6.0d0, rho, lgr, temp, lgt, -1.0d0, -1.0d0, &
         .true., .true., helm_res, ie)
      call emit_hex3(unit_no, 'HELM_AUX', 'lib_get', 'core', ie, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))

      ! Reset HELM defaults
      rq% coulomb_temp_cut_HELM = -1.0d0
      rq% coulomb_den_cut_HELM = -1.0d0
      rq% include_radiation = .true.
      rq% include_elec_pos = .true.

      ! Edge inputs for helmeos2aux (must_skip_elec_pos = .true. exercises ion/rad analytic NaN/Inf/-0 paths)
      helm_res = 0.0d0; off_table = .false.; ie = 0
      call helmeos2aux(neg0, -10.0d0, 1.0d0, 0.0d0, 4.0d0, 2.0d0, -1.0d0, -1.0d0, &
         helm_res, .false., .false., .true., off_table, ie)
      call emit_hex3(unit_no, 'HELM_AUX', 'edge_neg0T', 'core', ie, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))
      helm_res = 0.0d0; off_table = .false.; ie = 0
      call helmeos2aux(qnan, 6.0d0, 1.0d0, 0.0d0, 4.0d0, 2.0d0, -1.0d0, -1.0d0, &
         helm_res, .false., .true., .true., off_table, ie)
      call emit_hex3(unit_no, 'HELM_AUX', 'edge_nanT', 'core', ie, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))
      helm_res = 0.0d0; off_table = .false.; ie = 0
      call helmeos2aux(1.0d6, 6.0d0, pinf, pinf, 4.0d0, 2.0d0, -1.0d0, -1.0d0, &
         helm_res, .false., .true., .true., off_table, ie)
      call emit_hex3(unit_no, 'HELM_AUX', 'edge_infD', 'core', ie, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))

      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_helm

   subroutine mkdir_p_compat(dir_path)
      character(len=*), intent(in) :: dir_path
      call execute_command_line('mkdir -p "'//trim(dir_path)//'"')
   end subroutine mkdir_p_compat

   subroutine emit_fermi(unit_no)
      integer, intent(in) :: unit_no
      real(dp) :: dks(4), etas(10), thetas(5)
      real(dp) :: fd, fdeta, fdtheta
      integer :: i, j, k, idx
      character(len=24) :: cid

      dks = [-0.5d0, 0.5d0, 1.5d0, 2.5d0]
      ! Include negative etas (< -100) so (x - eta) >= 100 branches execute in both fdfunc1 and fdfunc2
      etas = [-500.0d0, -120.0d0, -10.0d0, neg0, 0.0d0, 3.3609d0, 10.0d0, 60.0d0, 250.0d0, 1000.0d0]
      thetas = [0.0d0, neg0, 1.0d-8, 1.0d-3, 5.0d0]

      idx = 0
      do i = 1, size(dks)
         do j = 1, size(etas)
            do k = 1, size(thetas)
               idx = idx + 1
               write(cid, '("fd_", I3.3)') idx
               call eos_fermi_dirac_integral(dks(i), etas(j), thetas(k), fd, fdeta, fdtheta)
               call emit_hex3(unit_no, 'FERMI', trim(cid), 'val', 0, fd, fdeta, fdtheta)
               if (mod(idx, 20) == 1) then
                  call dfermi(dks(i), etas(j), thetas(k), fd, fdeta, fdtheta)
                  call emit_hex3(unit_no, 'FERMI', trim(cid)//'_priv', 'val', 0, fd, fdeta, fdtheta)
               end if
            end do
         end do
      end do
      ! Edge values: Inf / NaN / tiny
      call eos_fermi_dirac_integral(0.5d0, 1.0d0, dtiny, fd, fdeta, fdtheta)
      call emit_hex3(unit_no, 'FERMI', 'edge_tiny_th', 'val', 0, fd, fdeta, fdtheta)
      call eos_fermi_dirac_integral(0.5d0, ninf, 1.0d-3, fd, fdeta, fdtheta)
      call emit_hex3(unit_no, 'FERMI', 'edge_ninf_eta', 'val', 0, fd, fdeta, fdtheta)
      call eos_fermi_dirac_integral(0.5d0, qnan, 1.0d-3, fd, fdeta, fdtheta)
      call emit_hex3(unit_no, 'FERMI', 'edge_nan_eta', 'val', 0, fd, fdeta, fdtheta)
   end subroutine emit_fermi

   subroutine emit_pc_tables(unit_no, sdir)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: sdir
      character(len=512) :: f_excor, f_fscr
      character(len=512) :: linebuf
      integer :: iu, i, j, ie, zions(5), iz, ridx
      real(dp) :: gamis(8), rs_v(7), gm_v(7)
      real(dp) :: fion, df_g, uion, du_g, pion, dp_g, cvii, dcv_g, pdtii, dpdt_g, pdrii, dpdr_g
      real(dp) :: fxc, uxc, pxc, cvxc, sxc, pdtxc, pdrxc
      real(dp) :: d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14
      real(dp) :: fscr, dfscr_r, dfscr_g, uscr, duscr_r, duscr_g, pscr, dpscr_r, dpscr_g
      real(dp) :: cvscr, dcvscr_r, dcvscr_g, pdtscr, dpdtscr_r, dpdtscr_g, pdrscr, dpdrscr_r, dpdrscr_g
      logical :: skip
      type(eosPC_Support_Info), pointer :: fq
      character(len=24) :: cid

      f_excor = trim(sdir)//'/test_EXCOR7.data'
      call do_create_EXCOR7_table(trim(f_excor))
      open(newunit=iu, file=trim(f_excor), status='old', action='read')
      do ridx = 1, 5
         read(iu, '(A)') linebuf
         write(cid, '("hdr_", I0)') ridx
         call emit_str(unit_no, 'EXCOR7_CREATE', trim(cid), 'line', 0, trim(linebuf))
      end do
      read(iu, '(A)') linebuf  ! col header
      call emit_str(unit_no, 'EXCOR7_CREATE', 'cols_1', 'line', 0, trim(linebuf))
      ! Read first 3 rows of block 1 and sample rows across logRS blocks
      do ridx = 1, 3
         read(iu, '(A)') linebuf
         write(cid, '("b1_r", I0)') ridx
         call emit_str(unit_no, 'EXCOR7_CREATE', trim(cid), 'line', 0, trim(linebuf))
      end do
      close(iu)

      zions = [1, 2, 6, 8, 26]
      do iz = 1, size(zions)
         write(f_fscr, '(A, "/test_FSCRliq8_Z", I0, ".data")') trim(sdir), zions(iz)
         call do_create_FSCRliq8_table(trim(f_fscr), zions(iz))
         open(newunit=iu, file=trim(f_fscr), status='old', action='read')
         do ridx = 1, 6
            read(iu, '(A)') linebuf
            write(cid, '("z", I0, "_h", I0)') zions(iz), ridx
            call emit_str(unit_no, 'FSCR_CREATE', trim(cid), 'line', 0, trim(linebuf))
         end do
         read(iu, '(A)') linebuf
         write(cid, '("z", I0, "_r1")') zions(iz)
         call emit_str(unit_no, 'FSCR_CREATE', trim(cid), 'line', 0, trim(linebuf))
         close(iu)
      end do

      ! get_FITION9 grid + boundaries + skip/edge
      gamis = [0.005d0, exp10(-2.0d0), 0.1d0, 1.0d0, 10.0d0, 175.0d0, exp10(6.5d0), 1.0d7]
      do i = 1, size(gamis)
         write(cid, '("fit_", I0)') i
         call get_FITION9(gamis(i), fion, df_g, uion, du_g, pion, dp_g, &
            cvii, dcv_g, pdtii, dpdt_g, pdrii, dpdr_g, skip, ie)
         call emit_int3(unit_no, 'PC_FITION9', trim(cid), 'skip', ie, merge(1, 0, skip), 0, 0)
         if (.not. skip .and. ie == 0) then
            call emit_hex3(unit_no, 'PC_FITION9', trim(cid), 'vals1', ie, fion, uion, pion)
            call emit_hex3(unit_no, 'PC_FITION9', trim(cid), 'vals2', ie, cvii, pdtii, pdrii)
            call emit_hex3(unit_no, 'PC_FITION9', trim(cid), 'ders1', ie, df_g, du_g, dp_g)
            call emit_hex3(unit_no, 'PC_FITION9', trim(cid), 'ders2', ie, dcv_g, dpdt_g, dpdr_g)
         end if
      end do

      ! get_EXCOR7 & get_FSCRliq8 grid across Zion = 1, 2, 6, 8, 26 + boundary + skip
      rs_v = [1.0d-4, exp10(-3.5d0), 1.0d-2, 0.1d0, 0.5d0, 1.0d0, 2.0d0]
      gm_v = [5.0d-3, exp10(-2.0d0), 0.5d0, 10.0d0, 500.0d0, exp10(4.0d0), 2.0d4]
      do i = 1, size(rs_v)
         do j = 1, size(gm_v)
            write(cid, '("xc_", I0, "_", I0)') i, j
            call get_EXCOR7(rs_v(i), gm_v(j), fxc, d1, d2, uxc, d3, d4, pxc, d5, d6, &
               cvxc, d7, d8, sxc, d9, d10, pdtxc, d11, d12, pdrxc, d13, d14, skip, ie)
            call emit_int3(unit_no, 'PC_EXCOR7', trim(cid), 'skip', ie, merge(1, 0, skip), 0, 0)
            if (.not. skip .and. ie == 0) then
               call emit_hex3(unit_no, 'PC_EXCOR7', trim(cid), 'vals', ie, fxc, uxc, pxc)
               call emit_hex3(unit_no, 'PC_EXCOR7', trim(cid), 'ders', ie, d1, d2, pdtxc)
            end if
         end do
      end do

      do iz = 1, size(zions)
         do i = 1, size(rs_v)
            do j = 1, size(gm_v)
               write(cid, '("z", I0, "_", I0, "_", I0)') zions(iz), i, j
               call get_FSCRliq8(zions(iz), rs_v(i), gm_v(j), &
                  fscr, dfscr_r, dfscr_g, uscr, duscr_r, duscr_g, pscr, dpscr_r, dpscr_g, &
                  cvscr, dcvscr_r, dcvscr_g, pdtscr, dpdtscr_r, dpdtscr_g, pdrscr, dpdrscr_r, dpdrscr_g, &
                  skip, ie)
               call emit_int3(unit_no, 'PC_FSCR', trim(cid), 'skip', ie, merge(1, 0, skip), 0, 0)
               if (.not. skip .and. ie == 0) then
                  call emit_hex3(unit_no, 'PC_FSCR', trim(cid), 'vals1', ie, fscr, uscr, pscr)
                  call emit_hex3(unit_no, 'PC_FSCR', trim(cid), 'vals2', ie, cvscr, pdtscr, pdrscr)
                  call emit_hex3(unit_no, 'PC_FSCR', trim(cid), 'ders', ie, dfscr_r, dfscr_g, dpdtscr_r)
               end if
            end do
         end do
      end do
      ! Invalid Zion check
      call get_FSCRliq8(0, 0.1d0, 1.0d0, &
         fscr, dfscr_r, dfscr_g, uscr, duscr_r, duscr_g, pscr, dpscr_r, dpscr_g, &
         cvscr, dcvscr_r, dcvscr_g, pdtscr, dpdtscr_r, dpdtscr_g, pdrscr, dpdrscr_r, dpdrscr_g, &
         skip, ie)
      call emit_int3(unit_no, 'PC_FSCR', 'bad_zion', 'skip', ie, merge(1, 0, skip), 0, 0)

      ! Verify EXCOR7 spline table metadata and Read_Cache round-trip using EXCOR7.bin
      fq => EXCOR7_data
      call emit_int3(unit_no, 'PC_CACHE', 'excor7_meta', 'dims', 0, fq% Zion, fq% nlnRS, fq% nlnGAME)
      call emit_hex3(unit_no, 'PC_CACHE', 'excor7_meta', 'rs_axes', 0, fq% lnRS_min, fq% lnRS_max, fq% dlnRS)
      call emit_hex3(unit_no, 'PC_CACHE', 'excor7_meta', 'gm_axes', 0, fq% lnGAME_min, fq% lnGAME_max, fq% dlnGAME)
      call emit_hex3(unit_no, 'PC_CACHE', 'excor7_tbl', 'v1_c1', 0, &
         fq% tbl(1, 1, 1, 1), fq% tbl(2, 1, 175, 300), fq% tbl(4, 7, 351, 601))
   end subroutine emit_pc_tables

   subroutine emit_pc_eos(unit_no, handle)
      integer, intent(in) :: unit_no, handle
      type(auto_diff_real_2var_order1) :: t_ad, x_ad, d_ad, g_ad, r_ad
      type(auto_diff_real_2var_order1) :: w0, w0x, w0t, w0xx, w0tt, w0xt
      type(auto_diff_real_2var_order1) :: w1, w1x, w1t, w1xx, w1tt, w1xt
      type(auto_diff_real_2var_order1) :: w2, w2x, w2t, w2xx, w2tt, w2xt
      type(auto_diff_real_2var_order1) :: w0xxx, w0xtt, w0xxt
      type(auto_diff_real_2var_order1) :: cj(16)
      type(auto_diff_real_2var_order1) :: dens, feid, peid, ueid, seid, cve, chite, chire
      type(auto_diff_real_2var_order1) :: dlndh, dlndt, dlndhh, dlndtt, dlndht
      type(auto_diff_real_2var_order1) :: fc1, uc1, pc1, sc1, cv1, pdt1, pdr1
      type(auto_diff_real_2var_order1) :: fc2, uc2, pc2, sc2, cv2, pdt2, pdr2
      type(auto_diff_real_2var_order1) :: prad_nkt, gami_m, tpt_m, pnkt, unkt, snk, cv_m, chir_m, chit_m
      real(dp) :: zmean, cmimean, z2mean, chis(9), temrs(3), ay(5), azion(5), acmi(5)
      real(dp) :: alfa, da_dt, da_dr, res(nv), d_dlnd(nv), d_dlnT(nv)
      real(dp), allocatable :: xa(:), d_dxa(:,:)
      integer, pointer :: chem_id(:), net_iso(:)
      integer :: i, j, ie, liqsol, species
      logical :: skip
      real(dp) :: X, Y, Z, abar, zbar, rho, T, lgr, lgt
      type(EoS_General_Info), pointer :: rq
      character(len=24) :: cid

      ! BLIN9 / BLIN9a / BLIN9c across all chi & temr regimes
      chis = [-20.0d0, -0.5d0, 0.55d0, 0.6d0, 5.0d0, 13.95d0, 14.0d0, 20.0d0, 100.0d0]
      temrs = [1.0d-4, 1.0d-2, 2.0d0]
      do i = 1, size(chis)
         do j = 1, size(temrs)
            t_ad = temrs(j); t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
            x_ad = chis(i); x_ad% d1val1 = 0.0d0; x_ad% d1val2 = 1.0d0
            write(cid, '("b_", I0, "_", I0)') i, j
            call BLIN9(t_ad, x_ad, w0, w0x, w0t, w0xx, w0tt, w0xt, &
               w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
            call emit_ad1(unit_no, 'PC_BLIN9', trim(cid), 'w0', 0, w0)
            call emit_ad1(unit_no, 'PC_BLIN9', trim(cid), 'w1', 0, w1)
            call emit_ad1(unit_no, 'PC_BLIN9', trim(cid), 'w2', 0, w2)
            call emit_ad1(unit_no, 'PC_BLIN9', trim(cid), 'w0xxx', 0, w0xxx)
            if (chis(i) < 1.0d0) then
               call BLIN9a(t_ad, x_ad, w0, w0x, w0t, w0xx, w0tt, w0xt, &
                  w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
               call emit_ad1(unit_no, 'PC_BLIN9A', trim(cid), 'w0', 0, w0)
               call emit_ad1(unit_no, 'PC_BLIN9A', trim(cid), 'w2xt', 0, w2xt)
            end if
            if (chis(i) >= 14.0d0) then
               call BLIN9c(t_ad, x_ad, w0, w0x, w0t, w0xx, w0tt, w0xt, &
                  w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
               call emit_ad1(unit_no, 'PC_BLIN9C', trim(cid), 'w0', 0, w0)
               call emit_ad1(unit_no, 'PC_BLIN9C', trim(cid), 'w0xtt', 0, w0xtt)
            end if
         end do
      end do

      ! SUBFERMJ (small X0 < 1e-4 & normal) + SOMMERF + ELECT11 + ELECT11a + CHEMFIT + CHEMFIT7
      do i = 1, 3
         if (i == 1) then
            t_ad = 1.0d-4; t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
            x_ad = 0.05d0; x_ad% d1val1 = 0.0d0; x_ad% d1val2 = 1.0d0  ! CMU1 = 5e-6 -> x0 < 1e-4
         else if (i == 2) then
            t_ad = 1.0d-2; t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
            x_ad = 15.0d0; x_ad% d1val1 = 0.0d0; x_ad% d1val2 = 1.0d0
         else
            t_ad = 1.0d0; t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
            x_ad = 100.0d0; x_ad% d1val1 = 0.0d0; x_ad% d1val2 = 1.0d0
         end if
         write(cid, '("sf_", I0)') i
         d_ad = x_ad * t_ad
         call SUBFERMJ(d_ad, cj(1), cj(2), cj(3), cj(4), cj(5), cj(6), cj(7), cj(8), &
            cj(9), cj(10), cj(11), cj(12), cj(13), cj(14), cj(15), cj(16))
         call emit_ad1(unit_no, 'PC_SUBFERMJ', trim(cid), 'cj00', 0, cj(1))
         call emit_ad1(unit_no, 'PC_SUBFERMJ', trim(cid), 'cj05', 0, cj(16))
         if (x_ad% val >= 0.5d0) then
            call SOMMERF(t_ad, x_ad, w0, w0x, w0t, w0xx, w0tt, w0xt, &
               w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
            call emit_ad1(unit_no, 'PC_SOMMERF', trim(cid), 'w0', 0, w0)
            call emit_ad1(unit_no, 'PC_SOMMERF', trim(cid), 'w2dt', 0, w2t)
         end if
      end do

      do i = 1, 5
         t_ad = 5.0d-1 * real(i, dp); t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
         x_ad = -5.0d0 + 9.0d0 * real(i - 1, dp); x_ad% d1val1 = 0.0d0; x_ad% d1val2 = 1.0d0
         write(cid, '("el_", I0)') i
         call ELECT11(t_ad, x_ad, dens, feid, peid, ueid, seid, cve, chite, chire, &
            dlndh, dlndt, dlndhh, dlndtt, dlndht)
         call emit_ad1(unit_no, 'PC_ELECT11', trim(cid), 'dens', 0, dens)
         call emit_ad1(unit_no, 'PC_ELECT11', trim(cid), 'peid', 0, peid)
         call emit_ad1(unit_no, 'PC_ELECT11', trim(cid), 'cve', 0, cve)
         call emit_ad1(unit_no, 'PC_ELECT11', trim(cid), 'chire', 0, chire)
         if (x_ad% val < 10.0d0) then
            call ELECT11a(t_ad, x_ad, dens, feid, peid, ueid, seid, cve, chite, chire, &
               dlndh, dlndt, dlndhh, dlndtt, dlndht)
            call emit_ad1(unit_no, 'PC_ELECT11A', trim(cid), 'dens', 0, dens)
            call emit_ad1(unit_no, 'PC_ELECT11A', trim(cid), 'dlndht', 0, dlndht)
         end if
      end do

      ! CHEMFIT & CHEMFIT7 (PF0 < 1e-4, THETA < 1e-5, relativistic)
      do i = 1, 4
         if (i == 1) then
            d_ad = 1.0d-10; t_ad = 1.0d0
         else if (i == 2) then
            d_ad = 1.0d6; t_ad = 1.0d-6
         else if (i == 3) then
            d_ad = 1.0d3; t_ad = 1.0d1
         else
            d_ad = 1.0d9; t_ad = 1.0d5
         end if
         d_ad% d1val1 = 0.0d0; d_ad% d1val2 = 1.0d0
         t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
         write(cid, '("cf_", I0)') i
         call CHEMFIT(d_ad, t_ad, x_ad)
         call emit_ad1(unit_no, 'PC_CHEMFIT', trim(cid), 'chi', 0, x_ad)
         r_ad = d_ad / 2.5733806d6
         g_ad = t_ad / 1.8778865d4
         call CHEMFIT7(r_ad, g_ad, x_ad, w0, 0, w1, w2, w0x)
         call emit_ad1(unit_no, 'PC_CHEMFIT7', trim(cid), 'chi', 0, x_ad)
      end do

      ! ANHARM8 & EOSFI8 (liquid, solid, error guards)
      do i = 1, 3
         g_ad = 10.0d0 ** real(i, dp); g_ad% d1val1 = -1.0d0; g_ad% d1val2 = 0.3d0
         t_ad = 0.05d0 * real(i * i, dp); t_ad% d1val1 = -1.0d0; t_ad% d1val2 = 0.5d0
         r_ad = 0.02d0 * real(i, dp); r_ad% d1val1 = 0.0d0; r_ad% d1val2 = -0.33d0
         write(cid, '("ef_", I0)') i
         call ANHARM8(g_ad, t_ad, fc1, uc1, pc1, cv1, pdt1, pdr1)
         call emit_ad1(unit_no, 'PC_ANHARM8', trim(cid), 'fah', 0, fc1)
         call emit_ad1(unit_no, 'PC_ANHARM8', trim(cid), 'pdrah', 0, pdr1)
         do liqsol = 0, 1
            call EOSFI8(liqsol, 12.0d0, 6.0d0, r_ad, g_ad, &
               fc1, uc1, pc1, sc1, cv1, pdt1, pdr1, fc2, uc2, pc2, sc2, cv2, pdt2, pdr2, ie)
            call emit_ad1(unit_no, 'PC_EOSFI8', trim(cid)//'_l'//char(48+liqsol), 'fc1', ie, fc1)
            call emit_ad1(unit_no, 'PC_EOSFI8', trim(cid)//'_l'//char(48+liqsol), 'sc2', ie, sc2)
         end do
      end do
      call EOSFI8(2, 12.0d0, 6.0d0, r_ad, g_ad, &
         fc1, uc1, pc1, sc1, cv1, pdt1, pdr1, fc2, uc2, pc2, sc2, cv2, pdt2, pdr2, ie)
      call emit_int3(unit_no, 'PC_EOSFI8', 'bad_liqsol', 'ierr', ie, 0, 0, 0)
      call EOSFI8(0, 0.05d0, 6.0d0, r_ad, g_ad, &
         fc1, uc1, pc1, sc1, cv1, pdt1, pdr1, fc2, uc2, pc2, sc2, cv2, pdt2, pdr2, ie)
      call emit_int3(unit_no, 'PC_EOSFI8', 'bad_cmi', 'ierr', ie, 0, 0, 0)

      ! MELANGE9 (NMIX=1, NMIX=4 unnormalized, liquid / crystal blend / solid)
      azion(1:4) = [1.0d0, 2.0d0, 6.0d0, 8.0d0]
      acmi(1:4)  = [1.007825d0, 4.002603d0, 12.0d0, 15.99491d0]
      do i = 1, 4
         ay(1:4) = [0.2d0, 0.3d0, 0.8d0, 0.7d0]  ! sums to 2.0 (> TINY from 1.0) -> triggers rescale
         rho = 10.0d0 ** real(2 + i, dp)
         T = 10.0d0 ** real(8 - i, dp)
         r_ad = rho; r_ad% d1val1 = 0.0d0; r_ad% d1val2 = 1.0d0
         t_ad = (T * 1.0d-6) / 0.3157746d0; t_ad% d1val1 = 1.0d-6 / 0.3157746d0; t_ad% d1val2 = 0.0d0
         write(cid, '("ml_", I0)') i
         call MELANGE9(4, ay(1:4), azion(1:4), acmi(1:4), r_ad, t_ad, 170.0d0, 180.0d0, &
            prad_nkt, dens, zmean, cmimean, z2mean, gami_m, x_ad, tpt_m, liqsol, &
            pnkt, unkt, snk, cv_m, chir_m, chit_m, ie)
         call emit_int3(unit_no, 'PC_MELANGE9', trim(cid), 'meta', ie, liqsol, 0, 0)
         call emit_hex3(unit_no, 'PC_MELANGE9', trim(cid), 'means', ie, zmean, cmimean, z2mean)
         call emit_ad1(unit_no, 'PC_MELANGE9', trim(cid), 'pnkt', ie, pnkt)
         call emit_ad1(unit_no, 'PC_MELANGE9', trim(cid), 'cv', ie, cv_m)
         call emit_ad1(unit_no, 'PC_MELANGE9', trim(cid), 'chir', ie, chir_m)
      end do

      ! Get_PC_alfa (both T and Gamma limits), Get_PC_Results & get_PC_for_eosdt
      call get_eos_ptr(handle, rq, ie)
      call setup_comp(['h1   ', 'he4  ', 'c12  ', 'o16  ', 'fe56 '], &
         [0.01d0, 0.02d0, 0.48d0, 0.48999d0, 1.0d-5], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))

      do i = 1, 2
         rq% PC_use_Gamma_limit_instead_of_T = (i == 1)
         rq% include_radiation = (i == 1)
         lgr = 5.0d0; lgt = 6.8d0
         rho = exp10(lgr); T = exp10(lgt)
         call Get_PC_alfa(rq, lgr, lgt, Z, abar, zbar, alfa, da_dt, da_dr, ie)
         call emit_hex3(unit_no, 'PC_EVAL', 'cfg_'//char(48+i), 'alfa', ie, alfa, da_dt, da_dr)

         res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dxa = 0.0d0
         call Get_PC_Results(rq, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
            rho, lgr, T, lgt, res, d_dlnd, d_dlnT, d_dxa, ie)
         call emit_res26(unit_no, 'PC_RES', 'cfg_'//char(48+i), ie, .false., res, d_dlnd, d_dlnT, species, d_dxa)

         res = 0.0d0; d_dlnd = 0.0d0; d_dlnT = 0.0d0; d_dxa = 0.0d0; skip = .false.
         call get_PC_for_eosdt(handle, .false., Z, X, abar, zbar, &
            species, chem_id, net_iso, xa, rho, lgr, T, lgt, 1.0d0, &
            res, d_dlnd, d_dlnT, d_dxa, skip, ie)
         call emit_res26(unit_no, 'PC_DT', 'cfg_'//char(48+i), ie, skip, res, d_dlnd, d_dlnT, species, d_dxa)
      end do
      rq% PC_use_Gamma_limit_instead_of_T = .true.
      rq% include_radiation = .true.
      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_pc_eos

   subroutine emit_cms(unit_no, handle)
      integer, intent(in) :: unit_no, handle
      integer :: ix, i, species, ie, iRho, iT
      type(eosCMS_X_Info), pointer :: c
      type(EoS_General_Info), pointer :: rq
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), alfa, da_dt, da_dr
      real(dp) :: X, Y, Z, abar, zbar, lgr, lgt, rho, T, lr0, lr1, lt0, lt1
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable :: xa(:), d_dxa(:,:)
      real(dp) :: d_dxa0(nv, 1)
      logical :: skip
      real(dp) :: lr_pts(6), lt_pts(6)
      character(len=24) :: cid

      d_dxa0 = 0.0d0
      call eosCMS_init(ie)
      call emit_int3(unit_no, 'CMS', 'init', 'loaded_sum', ie, &
         count(eosCMS_X_loaded), 0, 0)

      do ix = 1, CMS_num_Xs
         call load_eosCMS_table(ix, ie)
         c => eosCMS_X_data(ix)
         write(cid, '("tbl_", I2.2)') ix
         call emit_int3(unit_no, 'CMS_LOAD', trim(cid), 'dims', ie, &
            c% version, c% num_logTs, c% num_logRhos)
         call emit_hex3(unit_no, 'CMS_LOAD', trim(cid), 't_axes', ie, &
            c% logT_min, c% logT_max, c% delta_logT)
         call emit_hex3(unit_no, 'CMS_LOAD', trim(cid), 'rho_axes', ie, &
            c% logRho_min, c% logRho_max, c% delta_logRho)
         call emit_hex3(unit_no, 'CMS_LOAD', trim(cid), 'spline_corner', ie, &
            c% tbl1(1), c% tbl1(4 * nv * 100 + 1), c% tbl1(size(c% tbl1) - 4 * (nv - 16)))
      end do

      lr_pts = [-10.0d0, -8.0d0, -2.5d0, 1.5d0, 6.0d0, 8.0d0]
      lt_pts = [1.5d0, 2.0d0, 4.15d0, 6.25d0, 8.0d0, 9.0d0]
      do ix = 1, CMS_num_Xs, 3
         do i = 1, size(lr_pts)
            write(cid, '("fx_", I2.2, "_", I0)') ix, i
            call eval_eosCMS_fixed_X(ix, lr_pts(i), lt_pts(i), res, dlnt, dlnd, ie)
            call emit_res26(unit_no, 'CMS_FX', trim(cid), ie, .false., res, dlnd, dlnt, 0, d_dxa0)
         end do
      end do

      c => eosCMS_X_data(1)
      do i = 1, 3
         select case (i)
         case (1); lgr = -2.5d0; lgt = 4.15d0
         case (2); lgr = -20.0d0; lgt = 1.0d0
         case (3); lgr = 20.0d0; lgt = 12.0d0
         end select
         call locate_logRho(c, lgr, iRho, lr0, lr1)
         call cms_locate_logT(c, lgt, iT, lt0, lt1)
         write(cid, '("cloc_", I0)') i
         call emit_hex3(unit_no, 'CMS_LOC', trim(cid), 'rho', iRho, lr0, lr1, 0.0d0)
         call emit_hex3(unit_no, 'CMS_LOC', trim(cid), 't', iT, lt0, lt1, 0.0d0)
      end do

      call setup_comp(['h1 ', 'he4'], [0.70d0, 0.30d0], species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))
      call get_eos_ptr(handle, rq, ie)

      ! include_radiation direct check
      call eval_eosCMS_fixed_X(8, -2.0d0, 5.5d0, res, dlnt, dlnd, ie)
      call include_radiation(Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-2.0d0), -2.0d0, exp10(5.5d0), 5.5d0, res, dlnd, dlnt, d_dxa, ie)
      call emit_res26(unit_no, 'CMS_RAD', 'x070_mid', ie, .false., res, dlnd, dlnt, 0, d_dxa)

      ! Get_CMS_alfa across ramps + edges
      do i = 1, 8
         select case (i)
         case (1); lgr = -2.0d0; lgt = 4.5d0
         case (2); lgr = -7.0d0; lgt = 4.5d0
         case (3); lgr = 4.0d0; lgt = 4.5d0
         case (4); lgr = -2.0d0; lgt = 2.05d0
         case (5); lgr = -2.0d0; lgt = 7.45d0
         case (6); lgr = -1.5d0; lgt = 6.25d0
         case (7); lgr = qnan;   lgt = 4.5d0
         case (8); lgr = ninf;   lgt = 4.5d0
         end select
         write(cid, '("ca_", I0)') i
         call Get_CMS_alfa(rq, lgr, lgt, Z, abar, zbar, alfa, da_dt, da_dr, ie)
         call emit_hex3(unit_no, 'CMS_ALFA', trim(cid), 'alfa', ie, alfa, da_dt, da_dr)
      end do

      ! get_CMS_for_eosdt (interpolation & fixed composition index)
      rq% CMS_use_fixed_composition = .false.
      rq% include_radiation = .true.
      lgr = -1.0d0; lgt = 5.0d0; rho = exp10(lgr); T = exp10(lgt)
      call get_CMS_for_eosdt(handle, .false., Z, 0.72d0, abar, zbar, species, chem_id, net_iso, xa, &
         rho, lgr, T, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CMS_DT', 'interp_rad', ie, skip, res, dlnd, dlnt, species, d_dxa)

      rq% CMS_use_fixed_composition = .true.
      rq% CMS_fixed_composition_index = 5
      rq% include_radiation = .false.
      call get_CMS_for_eosdt(handle, .false., Z, 0.72d0, abar, zbar, species, chem_id, net_iso, xa, &
         rho, lgr, T, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CMS_DT', 'fixed5_norad', ie, skip, res, dlnd, dlnt, species, d_dxa)
      rq% CMS_use_fixed_composition = .false.
      rq% include_radiation = .true.
      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_cms

   subroutine emit_skye(unit_no, handle)
      integer, intent(in) :: unit_no, handle
      real(dp) :: edge_vals(9), ay(3), azion(3), acmi(3), weights(3), ya(3)
      type(auto_diff_real_2var_order3) :: x3, y3, f3, f_ion, f_coul, xne_ad, etaele_ad, xnefer_ad
      type(auto_diff_real_2var_order3) :: t_ad, d_ad, phase_ad, lat_t, lat_r, df_ext, ge_ad, rs_ad
      type(auto_diff_real_2var_order3) :: s_ad, e_ad, p_ad, f_mix
      type(auto_diff_real_2var_order3) :: cv, cp, chit, chid, gam1, gam2, gam3, nabad, cs
      real(dp) :: xne0, din
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), X, Y, Z, abar, zbar, temp, rho, lgt, lgr
      real(dp) :: alfa, da_dt, da_dr
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable :: xa(:), d_dxa(:,:)
      integer :: i, ie, species
      logical :: skip
      type(EoS_General_Info), pointer :: rq
      character(len=24) :: cid
      character(len=128) :: mix_rule

      edge_vals = [-1.0d300, -100.0d0, neg0, 0.0d0, 1.25d0, 100.0d0, 1.0d300, ninf, qnan]
      do i = 1, size(edge_vals)
         x3 = edge_vals(i); x3% d1val1 = 0.5d0; x3% d1val2 = -0.25d0
         write(cid, '("se_", I0)') i
         call emit_ad3(unit_no, 'SKYE_SAFE', trim(cid), 'exp', 0, safe_exp(x3))
         call emit_ad3(unit_no, 'SKYE_SAFE', trim(cid), 'tanh', 0, safe_tanh(x3))
      end do

      ! ocp_solid_harmonic_free_energy, ocp_solid_anharmonic_free_energy, deltaG_Ogata93, deltaG_PC13
      do i = 1, 3
         x3 = 200.0d0 * real(i, dp); x3% d1val1 = -1.0d0; x3% d1val2 = 0.5d0
         y3 = 0.25d0 * real(i, dp); y3% d1val1 = -0.5d0; y3% d1val2 = 0.25d0
         write(cid, '("ss_", I0)') i
         call emit_ad3(unit_no, 'SKYE_SOL', trim(cid), 'harm', 0, ocp_solid_harmonic_free_energy(x3, y3))
         call emit_ad3(unit_no, 'SKYE_SOL', trim(cid), 'anharm', 0, ocp_solid_anharmonic_free_energy(x3, y3))
         call emit_hex3(unit_no, 'SKYE_SOL', trim(cid), 'dg', 0, &
            deltaG_Ogata93(0.3d0, 1.33d0 * real(i, dp)), deltaG_PC13(0.3d0, 1.33d0 * real(i, dp)), 0.0d0)
      end do

      ! skye_ideal & skye_thermodynamics & skye_coulomb (liquid / phase blur / solid / multi-ion)
      ay = [0.45d0, 0.45d0, 0.10d0]
      azion = [6.0d0, 8.0d0, 10.0d0]
      acmi = [12.0d0, 15.99491d0, 19.99244d0]
      weights = acmi
      abar = sum(ay * acmi)
      zbar = sum(ay * azion)
      ya = ay

      do i = 1, 4
         select case (i)
         case (1); rho = 1.0d5; temp = 2.0d7   ! liquid
         case (2); rho = 1.0d7; temp = 8.0d6   ! phase blur / crystallization transition
         case (3); rho = 5.0d7; temp = 1.0d6   ! solid
         case (4); rho = 1.0d1; temp = 5.0d5   ! low density extrapolation / off-table edges
         end select
         lgr = log10(rho); lgt = log10(temp)
         t_ad = temp; t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
         d_ad = rho;  d_ad% d1val1 = 0.0d0; d_ad% d1val2 = 1.0d0
         write(cid, '("sk_", I0)') i

         f_ion = compute_F_ideal_ion(t_ad, d_ad, abar, 3, weights, ya)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'fion', 0, f_ion)
         xne_ad = compute_xne(d_ad, 1.0d0 / abar, zbar)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'xne', 0, xne_ad)
         din = rho * zbar / abar
         ie = 0
         call compute_ideal_ele(temp, rho, din, lgt, lgr, zbar, 1.0d0/abar, zbar/abar, &
            eos_ht, f3, etaele_ad, xnefer_ad, ie)
         ! compute_ideal_ele leaves ierr undefined upstream; always pass 0 cleanly for F/eta/xne
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'fele', 0, f3)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'etaele', 0, etaele_ad)

         call thermodynamics_from_free_energy(f_ion + f3, t_ad, d_ad, s_ad, e_ad, p_ad)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'sent', 0, s_ad)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'pres', 0, p_ad)
         call compute_derived_quantities(t_ad, d_ad, s_ad, e_ad, p_ad, &
            cv, cp, chit, chid, gam1, gam2, gam3, nabad, cs)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'cv', 0, cv)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'cp', 0, cp)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'gam1', 0, gam1)
         call emit_ad3(unit_no, 'SKYE_KERN', trim(cid), 'cs', 0, cs)
         call emit_hex3(unit_no, 'SKYE_KERN', trim(cid), 'deriv1', 0, cv% val, cp% val, chit% val)
         call emit_hex3(unit_no, 'SKYE_KERN', trim(cid), 'deriv2', 0, chid% val, gam2% val, gam3% val)
         call emit_hex3(unit_no, 'SKYE_KERN', trim(cid), 'deriv3', 0, nabad% val, gam1% val, cs% val)

         mix_rule = 'PC'
         call nonideal_corrections(3, ay, azion, acmi, 150.0d0, 120.0d0, mix_rule, &
            d_ad, t_ad, xne_ad, abar, f_coul, lat_t, lat_r, phase_ad)
         call emit_ad3(unit_no, 'SKYE_COUL', trim(cid)//'_pc', 'fcoul', 0, f_coul)
         call emit_ad3(unit_no, 'SKYE_COUL', trim(cid)//'_pc', 'phase', 0, phase_ad)
         call emit_ad3(unit_no, 'SKYE_COUL', trim(cid)//'_pc', 'latT', 0, lat_t)
         mix_rule = 'Ogata'
         call nonideal_corrections(3, ay, azion, acmi, 150.0d0, 120.0d0, mix_rule, &
            d_ad, t_ad, xne_ad, abar, f_coul, lat_t, lat_r, phase_ad)
         call emit_ad3(unit_no, 'SKYE_COUL', trim(cid)//'_og', 'fcoul', 0, f_coul)
      end do

      ! Single-species pure C12 (covers ay(1)=1 branch in nonideal_corrections & blur search)
      ay(1) = 1.0d0; azion(1) = 6.0d0; acmi(1) = 12.0d0
      t_ad = 3.5d6; t_ad% d1val1 = 1.0d0; t_ad% d1val2 = 0.0d0
      d_ad = 2.0d6; d_ad% d1val1 = 0.0d0; d_ad% d1val2 = 1.0d0
      xne_ad = compute_xne(d_ad, 1.0d0 / 12.0d0, 6.0d0)
      mix_rule = 'PC'
      call nonideal_corrections(1, ay(1:1), azion(1:1), acmi(1:1), 100.0d0, 200.0d0, mix_rule, &
         d_ad, t_ad, xne_ad, 12.0d0, f_coul, lat_t, lat_r, phase_ad)
      call emit_ad3(unit_no, 'SKYE_COUL', 'c12_blur', 'fcoul', 0, f_coul)
      call emit_ad3(unit_no, 'SKYE_COUL', 'c12_blur', 'phase', 0, phase_ad)

      ! Get_Skye_EOS_Results & get_Skye_for_eosdt with use_ion_offsets T/F and mixing rules
      call setup_comp(['he4  ', 'c12  ', 'o16  ', 'ne20 ', 'mg24 '], &
         [0.02d0, 0.48d0, 0.4999999d0, 1.0d-7, 1.0d-12], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))
      call get_eos_ptr(handle, rq, ie)
      do i = 1, 2
         rq% Skye_use_ion_offsets = (i == 1)
         rq% Skye_solid_mixing_rule = merge('PC   ', 'Ogata', i == 1)
         rho = 1.0d7; temp = 5.0d6; lgr = log10(rho); lgt = log10(temp)
         res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0
         call Get_Skye_EOS_Results(rq, Z, X, abar, zbar, rho, lgr, temp, lgt, &
            species, chem_id, xa, res, dlnd, dlnt, d_dxa, ie)
         call emit_res26(unit_no, 'SKYE_RES', 'cfg_'//char(48+i), ie, .false., res, dlnd, dlnt, 0, d_dxa)
         res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
         call get_Skye_for_eosdt(handle, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
            rho, lgr, temp, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
         call emit_res26(unit_no, 'SKYE_DT', 'cfg_'//char(48+i), ie, skip, res, dlnd, dlnt, species, d_dxa)
      end do
      rq% Skye_use_ion_offsets = .true.
      rq% Skye_solid_mixing_rule = 'PC'
      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_skye

   subroutine emit_dt_tables(unit_no, handle, mdir)
      integer, intent(in) :: unit_no, handle
      character(len=*), intent(in) :: mdir
      type(EoS_General_Info), pointer :: rq
      type(EosDT_XZ_Info), pointer :: ep
      type(DT_xz_Info), pointer :: xz_opal, xz_free
      character(len=512) :: fn, cfn, tcfn
      integer :: ie, iz, ix, species, i, k, iounit_c, ios_c, iQ_loc, iT_loc
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), d_dX(nv), d_dZ(nv), d_dxa0(nv, 1)
      real(dp) :: q0, q1, t0_loc, t1_loc
      real(dp), allocatable :: xa(:), d_dxa(:,:)
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp) :: X, Y, Z, abar, zbar, rho, lgr, T, lgt
      logical :: skip
      character(len=24) :: cid

      call get_eos_ptr(handle, rq, ie)
      xz_opal => eosDT_xz_struct
      xz_free => FreeEOS_xz_struct
      d_dxa0 = 0.0d0

      ! Get_eosDT_Table_Filenames (::setstr for 00, 02, 10, 100, _CO, custom suffix/prefix)
      call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_opal, 1, 1, trim(mdir)//'/data', fn, cfn, tcfn)
      call emit_str(unit_no, 'DT_FNAMES', 'opal_z00_x00', 'fn', 0, trim(fn(len_trim(mdir)+2:)))
      call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_opal, 6, 1, trim(mdir)//'/data', fn, cfn, tcfn)
      call emit_str(unit_no, 'DT_FNAMES', 'opal_z00_x100', 'fn', 0, trim(fn(len_trim(mdir)+2:)))
      call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_opal, 3, 2, trim(mdir)//'/data', fn, cfn, tcfn)
      call emit_str(unit_no, 'DT_FNAMES', 'opal_z02_x40', 'fn', 0, trim(fn(len_trim(mdir)+2:)))
      call Get_eosDT_Table_Filenames(rq, eosdt_max_FreeEOS, xz_free, 1, 13, trim(mdir)//'/data', fn, cfn, tcfn)
      call emit_str(unit_no, 'DT_FNAMES', 'free_z80_co', 'fn', 0, trim(fn(len_trim(mdir)+2:)))
      call Get_eosDT_Table_Filenames(rq, eosdt_max_FreeEOS, xz_free, 1, 15, trim(mdir)//'/data', fn, cfn, tcfn)
      call emit_str(unit_no, 'DT_FNAMES', 'free_z100_co', 'fn', 0, trim(fn(len_trim(mdir)+2:)))

      call check_for_error_in_eosDT_data(0, 'ok')
      call emit_int3(unit_no, 'DT_LOAD', 'check_err0', 'ok', 0, 1, 0, 0)

      ! Load representative OPAL_SCVH & FreeEOS slices (triggers Load1_eosDT_Table, Make_XEoS_Interpolation_Data, Check_XEoS_Interpolation_Data)
      do iz = 1, eosDT_XZ_struct% nZs
         do ix = 1, eosDT_XZ_struct% nXs_for_Z(iz)
            if (ix == 1 .or. ix == 3 .or. ix == eosDT_XZ_struct% nXs_for_Z(iz)) then
               call load_single_eosDT_table_by_id(rq, eosdt_OPAL_SCVH, ep, ix, iz, ie)
               write(cid, '("op_", I2.2, "_", I2.2)') iz, ix
               call emit_int3(unit_no, 'DT_LOAD', trim(cid), 'dims', ie, &
                  ep% version, ep% num_logQs, ep% num_logTs)
               call emit_hex3(unit_no, 'DT_LOAD', trim(cid), 'spline_corner', ie, &
                  ep% tbl1(1), ep% tbl1(4 * nv * 50 + 1), ep% tbl1(size(ep% tbl1) - 4 * (nv - 16)))
            end if
         end do
      end do
      do iz = 1, FreeEOS_XZ_struct% nZs
         if (iz == 1 .or. iz == 2 .or. iz == 13 .or. iz == 15) then
            do ix = 1, FreeEOS_XZ_struct% nXs_for_Z(iz)
               if (ix == 1 .or. ix == FreeEOS_XZ_struct% nXs_for_Z(iz)) then
                  call load_single_eosDT_table_by_id(rq, eosdt_max_FreeEOS, ep, ix, iz, ie)
                  write(cid, '("fr_", I2.2, "_", I2.2)') iz, ix
                  call emit_int3(unit_no, 'DT_LOAD', trim(cid), 'dims', ie, &
                     ep% version, ep% num_logQs, ep% num_logTs)
                  call emit_hex3(unit_no, 'DT_LOAD', trim(cid), 'spline_corner', ie, &
                     ep% tbl1(1), ep% tbl1(4 * nv * 50 + 1), ep% tbl1(size(ep% tbl1) - 4 * (nv - 16)))
               end if
            end do
         end if
      end do

      ! Read_EoS_Cache direct check on an OPAL_SCVH and FreeEOS cache just written to scratch
      call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_opal, 3, 2, trim(mdir)//'/data', fn, cfn, tcfn)
      call load_single_eosDT_table_by_id(rq, eosdt_OPAL_SCVH, ep, 3, 2, ie)
      iounit_c = alloc_iounit(ie)
      call Read_EoS_Cache(0.40d0, 0.02d0, ep, cfn, iounit_c, ios_c)
      call free_iounit(iounit_c)
      call emit_hex3(unit_no, 'DT_CACHE', 'opal_02z40x', 'v_mid', ios_c, &
         ep% tbl1(1), ep% tbl1(4 * nv * 500 + 1), ep% tbl1(size(ep% tbl1) - 4 * (nv - 16)))

      ! Direct Get1_eosdt_XTable_Results (interior first so upstream already-loaded
      ! load_single_eosDT_table_by_id early return without ierr=0 does not inherit -1)
      do i = 1, 3
         do k = 1, 2
            if (k == 1) then
               iz = 2; ix = 3  ! OPAL Z=0.02, X=0.40
            else
               iz = 13; ix = 1 ! FreeEOS Z=0.80, X=0.0_CO
            end if
            if (i == 1) then
               lgr = -3.0d0; lgt = 5.5d0
            else if (i == 2) then
               lgr = -20.0d0; lgt = 1.5d0  ! out-of-bounds (return_ierr_beyond_table_bounds = .true.)
            else
               lgr = 8.0d0; lgt = 8.5d0
            end if
            res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0
            write(cid, '("xt_k", I0, "_", I0)') k, i
            if (i == 1) ie = ios_c
            call Get1_eosdt_XTable_Results(rq, merge(eosdt_OPAL_SCVH, eosdt_max_FreeEOS, k == 1), &
               ix, iz, exp10(lgr), lgr, exp10(lgt), lgt, res, dlnd, dlnt, ie)
            call emit_res26(unit_no, 'DT_XTABLE', trim(cid), ie, .false., res, dlnd, dlnt, 0, d_dxa0)
         end do
      end do

      ! Locate_logQ & Locate_logT direct edge coverage (interior, out-of-bounds, NaN)
      call load_single_eosDT_table_by_id(rq, eosdt_OPAL_SCVH, ep, 3, 2, ie)
      do i = 1, 3
         select case (i)
         case (1); lgr = -3.0d0; lgt = 5.5d0
         case (2); lgr = -25.0d0; lgt = 1.0d0
         case (3); lgr = qnan; lgt = qnan
         end select
         iQ_loc = 0; q0 = 0.0d0; q1 = 0.0d0; ie = 0
         call Locate_logQ(rq, ep, lgr, iQ_loc, q0, q1, ie)
         write(cid, '("dloc_", I0)') i
         call emit_hex3(unit_no, 'DT_LOC', trim(cid), 'logq', ie, q0, q1, real(iQ_loc, dp))
         iT_loc = 0; t0_loc = 0.0d0; t1_loc = 0.0d0; ie = 0
         call Locate_logT(rq, ep, lgt, iT_loc, t0_loc, t1_loc, ie)
         call emit_hex3(unit_no, 'DT_LOC', trim(cid), 'logt', ie, t0_loc, t1_loc, real(iT_loc, dp))
      end do

      ! Get1_eosdt_Results (+ ::do_interp2) and Get1_eosdt_for_X (+ ::do_linear) across linear/cubic X & Z
      do k = 1, 2
         rq% eosDT_use_linear_interp_for_X = (k == 1)
         do i = 1, 4
            select case (i)
            case (1); X = 0.0d0;  Z = 0.0d0
            case (2); X = 0.53d0; Z = 0.015d0
            case (3); X = 0.85d0; Z = 0.035d0
            case (4); X = 0.12d0; Z = 0.75d0
            end select
            lgr = -2.0d0; lgt = 5.2d0
            res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dX = 0.0d0; d_dZ = 0.0d0
            write(cid, '("gx_k", I0, "_", I0)') k, i
            call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_free, 2, X, exp10(lgr), lgr, exp10(lgt), lgt, &
               res, dlnd, dlnt, d_dX, ie)
            call emit_res26(unit_no, 'DT_FORX', trim(cid), ie, .false., res, dlnd, dlnt, 0, d_dxa0)
            call emit_hex3(unit_no, 'DT_FORX', trim(cid), 'ddx', ie, d_dX(i_lnPgas), d_dX(i_lnE), d_dX(i_lnS))

            res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dX = 0.0d0; d_dZ = 0.0d0
            call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_free, Z, X, exp10(lgr), lgr, exp10(lgt), lgt, &
               res, dlnd, dlnt, d_dX, d_dZ, ie)
            call emit_res26(unit_no, 'DT_GET1', trim(cid), ie, .false., res, dlnd, dlnt, 0, d_dxa0)
            call emit_hex3(unit_no, 'DT_GET1', trim(cid), 'ddxz', ie, d_dX(i_lnPgas), d_dZ(i_lnPgas), d_dZ(i_lnE))
         end do
      end do
      ! Trigger Get1_eosdt_for_X::do_linear on unequal-spaced Z=0.10 (iz=6)
      rq% eosDT_use_linear_interp_for_X = .false.
      lgr = -2.0d0; lgt = 5.2d0
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dX = 0.0d0
      call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_free, 6, 0.25d0, exp10(lgr), lgr, exp10(lgt), lgt, &
         res, dlnd, dlnt, d_dX, ie)
      call emit_res26(unit_no, 'DT_FORX', 'gx_unequal_z10', ie, .false., res, dlnd, dlnt, 0, d_dxa0)
      call emit_hex3(unit_no, 'DT_FORX', 'gx_unequal_z10', 'ddx', ie, d_dX(i_lnPgas), d_dX(i_lnE), d_dX(i_lnS))

      ! ideal.f90 (ideal_eos exercised via get_ideal_eos_results & get_ideal_for_eosdt)
      call setup_comp(['h1   ', 'he4  ', 'c12  ', 'fe56 '], [0.70d0, 0.28d0, 0.02d0, 1.0d-12], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0
      call get_ideal_eos_results(rq, Z, X, abar, zbar, exp10(-6.0d0), -6.0d0, exp10(4.0d0), 4.0d0, &
         species, chem_id, xa, res, dlnd, dlnt, d_dxa, ie)
      call emit_res26(unit_no, 'IDEAL', 'std_trace', ie, .false., res, dlnd, dlnt, species, d_dxa)
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_ideal_for_eosdt(handle, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-6.0d0), -6.0d0, exp10(4.0d0), 4.0d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'IDEAL', 'dt_trace', ie, skip, res, dlnd, dlnt, species, d_dxa)
      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_dt_tables

   subroutine emit_dt_cascade_other(unit_no)
      integer, intent(in) :: unit_no
      integer :: h, ie, species, i, comp_id
      type(EoS_General_Info), pointer :: rq
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable :: xa(:), d_dxa(:,:)
      real(dp) :: X, Y, Z, abar, zbar, lgr, lgt, rho, T, alfa, da_dr, da_dt
      real(dp) :: res(nv), dlnd(nv), dlnt(nv)
      logical :: skip
      integer :: comps(7)
      real(dp) :: op_lt(11), op_lr(11), op_z(11)
      character(len=24) :: cid

      call setup_comp(['h1 ', 'he4', 'c12', 'o16'], [0.70d0, 0.28d0, 0.01d0, 0.01d0], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(nv, species))
      h = alloc_eos_handle(ie)
      call get_eos_ptr(h, rq, ie)

      ! 1. Test_one_eosDT_component over all 7 components + linear/log/bad combos
      comps = [i_eos_HELM, i_eos_OPAL_SCVH, i_eos_FreeEOS, i_eos_PC, i_eos_Skye, i_eos_CMS, i_eos_ideal]
      do i = 1, 7
         comp_id = comps(i)
         select case (comp_id)
         case (i_eos_PC);   lgr = 5.0d0;  lgt = 6.8d0
         case (i_eos_Skye); lgr = 5.0d0;  lgt = 6.8d0
         case (i_eos_CMS);  lgr = -1.0d0; lgt = 5.0d0
         case default;      lgr = -2.0d0; lgt = 5.5d0
         end select
         rho = exp10(lgr); T = exp10(lgt)
         res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0
         write(cid, '("comp_", I0)') comp_id
         call Test_one_eosDT_component(rq, comp_id, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
            rho, arg_not_provided, arg_not_provided, lgt, res, dlnd, dlnt, d_dxa, ie)
         call emit_res26(unit_no, 'TEST1_COMP', trim(cid), ie, .false., res, dlnd, dlnt, species, d_dxa)
      end do
      call Test_one_eosDT_component(rq, i_eos_HELM, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-15.0d0), -15.0d0, exp10(6.0d0), 6.0d0, res, dlnd, dlnt, d_dxa, ie)
      call emit_int3(unit_no, 'TEST1_COMP', 'helm_offtbl', 'ierr', ie, 0, 0, 0)
      call Test_one_eosDT_component(rq, i_eos_HELM, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         -1.0d0, arg_not_provided, 1.0d6, 6.0d0, res, dlnd, dlnt, d_dxa, ie)
      call emit_int3(unit_no, 'TEST1_COMP', 'neg_rho', 'ierr', ie, 0, 0, 0)
      call Test_one_eosDT_component(rq, 999, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         1.0d0, 0.0d0, 1.0d6, 6.0d0, res, dlnd, dlnt, d_dxa, ie)
      call emit_int3(unit_no, 'TEST1_COMP', 'bad_which', 'ierr', ie, 0, 0, 0)

      ! 2. get_opal_scvh_alfa_and_partials covering ALL regions < logT1 + Z scaling + NaN edge
      ! Note: upstream omits ierr=0 on normal exits (and da_* when logT >= logT1);
      ! conditional call avoids -O2 DSE of ie=0 (matching get_level5_for_eosdt).
      op_lt = [7.55d0, 5.5d0, 7.55d0, 5.5d0, 3.35d0, 5.5d0, 4.895d0, 7.55d0, 5.5d0, 3.7d0, 5.5d0]
      op_lr = [3.495d0, -2.0d0, 0.0d0, 3.49d0, -6.0d0, -14.89d0, -14.8905d0, 3.49d0, 0.5d0, -4.0d0, 3.49d0]
      op_z  = [0.038d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.07d0, 0.02d0, 0.038d0]
      do i = 1, 11
         write(cid, '("opreg_", I2.2)') i
         ie = 0; alfa = 0.0d0; da_dr = 0.0d0; da_dt = 0.0d0
         if (h > 0) call get_opal_scvh_alfa_and_partials(rq, op_lt(i), op_lr(i), op_z(i), alfa, da_dr, da_dt, ie)
         call emit_hex3(unit_no, 'OPAL_ALFA', trim(cid), 'alfa', ie, alfa, da_dr, da_dt)
      end do
      ie = 0; alfa = 0.0d0; da_dr = 0.0d0; da_dt = 0.0d0
      if (h > 0) call get_opal_scvh_alfa_and_partials(rq, qnan, -2.0d0, 0.02d0, alfa, da_dr, da_dt, ie)
      call emit_hex3(unit_no, 'OPAL_ALFA', 'edge_nanT', 'alfa', ie, alfa, da_dr, da_dt)
      ie = 0; alfa = 0.0d0; da_dr = 0.0d0; da_dt = 0.0d0
      if (h > 0) call get_opal_scvh_alfa_and_partials(rq, 5.5d0, qnan, 0.02d0, alfa, da_dr, da_dt, ie)
      call emit_hex3(unit_no, 'OPAL_ALFA', 'edge_nanR', 'alfa', ie, alfa, da_dr, da_dt)

      ! 3. get_other_for_eosdt & get_level0_for_eosdt & level1..6 cascade + combine_for_eosdt
      rq% other_eos_frac => r2_other_eos_frac
      rq% other_eos_component => r2_other_eos_component
      rq% other_eos_results => r2_other_eos_results
      lgr = -2.0d0; lgt = 5.5d0; rho = exp10(lgr); T = exp10(lgt)

      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_other_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         rho, lgr, T, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'OTHER_HOOK', 'direct', ie, skip, res, dlnd, dlnt, species, d_dxa)

      rq% use_other_eos_component = .true.
      rq% use_other_eos_results = .true.
      force_other_ierr = .false.
      hook_frac_override = 0.35d0
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level0_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         rho, lgr, T, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'OTHER_HOOK', 'lvl0_blend', ie, skip, res, dlnd, dlnt, species, d_dxa)

      ! ierr => skip in get_level0 / combine_for_eosdt when okay_to_convert_ierr_to_skip = .true.
      force_other_ierr = .true.
      rq% okay_to_convert_ierr_to_skip = .true.
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call eosDT_get(h, species, chem_id, net_iso, xa, rho, lgr, T, lgt, res, dlnd, dlnt, d_dxa, ie)
      call emit_res26(unit_no, 'OTHER_HOOK', 'ierr_to_skip', ie, skip, res, dlnd, dlnt, species, d_dxa)

      rq% okay_to_convert_ierr_to_skip = .false.
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0
      call get_level0_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         rho, lgr, T, lgt, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_int3(unit_no, 'OTHER_HOOK', 'ierr_prop', 'skip_ierr', ie, merge(1, 0, skip), 0, 0)
      force_other_ierr = .false.
      rq% use_other_eos_component = .false.
      rq% use_other_eos_results = .false.
      rq% okay_to_convert_ierr_to_skip = .true.

      ! 4. Sweep cascade levels 1..6 explicitly across all toggles
      ! Level 1 (CMS blend)
      rq% use_CMS = .true.
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level1_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-1.5d0), -1.5d0, exp10(5.0d0), 5.0d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl1_cms', ie, skip, res, dlnd, dlnt, species, d_dxa)
      rq% use_CMS = .false.

      ! Level 2 (Skye blend)
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level2_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(4.5d0), 4.5d0, exp10(6.7d0), 6.7d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl2_skye', ie, skip, res, dlnd, dlnt, species, d_dxa)

      ! Level 3 (PC blend)
      rq% use_PC = .true.
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level3_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(2.9d0), 2.9d0, exp10(6.2d0), 6.2d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl3_pc', ie, skip, res, dlnd, dlnt, species, d_dxa)
      rq% use_PC = .false.

      ! Level 4 (FreeEOS blend)
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level4_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-3.0d0), -3.0d0, exp10(5.5d0), 5.5d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl4_free', ie, skip, res, dlnd, dlnt, species, d_dxa)

      ! Level 5 (OPAL/SCVH blend)
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level5_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-3.0d0), -3.0d0, exp10(5.5d0), 5.5d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl5_opal', ie, skip, res, dlnd, dlnt, species, d_dxa)

      ! Level 6 (HELM / ideal inside & outside HELM polygon -> skip_1st switches to ideal!)
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0; skip = .false.
      call get_level6_for_eosdt(h, .false., Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         exp10(-12.5d0), -12.5d0, exp10(4.5d0), 4.5d0, 1.0d0, res, dlnd, dlnt, d_dxa, skip, ie)
      call emit_res26(unit_no, 'CASCADE', 'lvl6_ideal', ie, skip, res, dlnd, dlnt, species, d_dxa)

      ! Full eosDT_get with all high tables disabled -> reaches get_level6 + ideal
      rq% use_Skye = .false.; rq% use_PC = .false.; rq% use_FreeEOS = .false.; rq% use_OPAL_SCVH = .false.
      res = 0.0d0; dlnd = 0.0d0; dlnt = 0.0d0; d_dxa = 0.0d0
      call eosDT_get(h, species, chem_id, net_iso, xa, exp10(-12.05d0), -12.05d0, exp10(5.0d0), 5.0d0, &
         res, dlnd, dlnt, d_dxa, ie)
      call emit_res26(unit_no, 'CASCADE', 'dt_helm_ideal_blend', ie, .false., res, dlnd, dlnt, species, d_dxa)

      call free_eos_handle(h)
      deallocate(chem_id, net_iso, xa, d_dxa)
   end subroutine emit_dt_cascade_other

   subroutine emit_inverse_pt(unit_no, handle)
      integer, intent(in) :: unit_no, handle
      integer, pointer :: chem_id(:), net_iso(:)
      real(dp), allocatable :: xa(:), d_dxa(:,:), d_dxa_dt(:,:)
      real(dp) :: X, Y, Z, abar, zbar, res(nv), dlnd(nv), dlnt(nv)
      real(dp) :: res2(num_eos_basic_results), dlnd2(num_eos_basic_results), dlnt2(num_eos_basic_results)
      real(dp) :: lgr_0, lgt_0, rho_0, T_0, pgas_0, lgpgas_0, other_val
      real(dp) :: lgt_res, lgr_res, rho_res, lgpgas_res, dlnr_dlnp, dlnr_dlnt
      integer :: species, ie, calls, i, wh(5)
      character(len=24) :: cid

      call setup_comp(['h1 ', 'he4', 'c12', 'o16'], [0.70d0, 0.28d0, 0.01d0, 0.01d0], &
         species, chem_id, net_iso, xa, X, Y, Z, abar, zbar)
      allocate(d_dxa(num_eos_d_dxa_results, species), d_dxa_dt(nv, species))

      lgr_0 = -2.0d0; lgt_0 = 6.0d0; rho_0 = exp10(lgr_0); T_0 = exp10(lgt_0)
      call eosDT_get(handle, species, chem_id, net_iso, xa, rho_0, lgr_0, T_0, lgt_0, &
         res, dlnd, dlnt, d_dxa_dt, ie)
      pgas_0 = exp(res(i_lnPgas)); lgpgas_0 = res(i_lnPgas) / ln10

      wh = [0, i_lnPgas, i_lnE, i_lnS, i_grad_ad]
      do i = 1, 5
         if (wh(i) == 0) then
            other_val = log(pgas_0 + crad * T_0**4 / 3.0d0)
         else
            other_val = res(wh(i))
         end if
         write(cid, '("dtr_", I0)') wh(i)
         call eosDT_get_Rho(handle, species, chem_id, net_iso, xa, lgt_0, wh(i), other_val, &
            1.0d-10, 1.0d-10, 40, lgr_0 + 0.15d0, arg_not_provided, arg_not_provided, &
            arg_not_provided, arg_not_provided, lgr_res, res2, dlnd2, dlnt2, d_dxa, calls, ie)
         call emit_hex3(unit_no, 'INV_DTRHO', trim(cid), 'root', ie, lgr_res, res2(i_lnPgas), res2(i_lnE))
         call emit_int3(unit_no, 'INV_DTRHO', trim(cid), 'calls', ie, calls, 0, 0)

         if (wh(i) /= i_grad_ad) then
            write(cid, '("dtt_", I0)') wh(i)
            call eosDT_get_T(handle, species, chem_id, net_iso, xa, lgr_0, wh(i), other_val, &
               1.0d-10, 1.0d-10, 40, lgt_0 - 0.12d0, arg_not_provided, arg_not_provided, &
               arg_not_provided, arg_not_provided, lgt_res, res2, dlnd2, dlnt2, d_dxa, calls, ie)
            call emit_hex3(unit_no, 'INV_DTT', trim(cid), 'root', ie, lgt_res, res2(i_lnPgas), res2(i_lnS))
            call emit_int3(unit_no, 'INV_DTT', trim(cid), 'calls', ie, calls, 0, 0)
         end if
      end do
      ! do_safe_get_Rho_T x > 50 guard
      call eosDT_get_T(handle, species, chem_id, net_iso, xa, lgr_0, i_lnE, res(i_lnE), &
         1.0d-9, 1.0d-9, 10, 51.0d0, arg_not_provided, arg_not_provided, &
         arg_not_provided, arg_not_provided, lgt_res, res2, dlnd2, dlnt2, d_dxa, calls, ie)
      call emit_int3(unit_no, 'INV_DTT', 'x_gt50', 'ierr_calls', ie, calls, 0, 0)

      ! eosPT_get, Get_PT_Results_using_DT (+ ::do_partials), eosPT_get_T (+ bounds & no bounds), get_Pgas
      call eosPT_get(handle, species, chem_id, net_iso, xa, pgas_0, arg_not_provided, arg_not_provided, lgt_0, &
         rho_res, lgr_res, dlnr_dlnp, dlnr_dlnt, res2, dlnd2, dlnt2, d_dxa, ie)
      call emit_hex3(unit_no, 'INV_PT', 'pt_mixed_args', 'state', ie, rho_res, dlnr_dlnp, dlnr_dlnt)
      call emit_res26(unit_no, 'INV_PT', 'pt_mixed_args', ie, .false., res2, dlnd2, dlnt2, species, d_dxa)

      call eosPT_get_T(handle, species, chem_id, net_iso, xa, lgpgas_0, i_lnS, res(i_lnS), &
         1.0d-9, 1.0d-9, 40, lgt_0 + 0.15d0, arg_not_provided, arg_not_provided, &
         arg_not_provided, arg_not_provided, lgt_res, rho_res, lgr_res, dlnr_dlnp, dlnr_dlnt, &
         res2, dlnd2, dlnt2, d_dxa, calls, ie)
      call emit_hex3(unit_no, 'INV_PTT', 'lnS_nobnd', 'root', ie, lgt_res, rho_res, dlnr_dlnt)
      call emit_int3(unit_no, 'INV_PTT', 'lnS_nobnd', 'calls', ie, calls, 0, 0)

      call eosPT_get_T(handle, species, chem_id, net_iso, xa, lgpgas_0, i_lnE, res(i_lnE), &
         1.0d-9, 1.0d-9, 40, lgt_0, lgt_0 - 0.5d0, lgt_0 + 0.5d0, &
         arg_not_provided, arg_not_provided, lgt_res, rho_res, lgr_res, dlnr_dlnp, dlnr_dlnt, &
         res2, dlnd2, dlnt2, d_dxa, calls, ie)
      call emit_hex3(unit_no, 'INV_PTT', 'lnE_withbnd', 'root', ie, lgt_res, rho_res, dlnr_dlnp)
      call emit_int3(unit_no, 'INV_PTT', 'lnE_withbnd', 'calls', ie, calls, 0, 0)

      call pt_get_Pgas(handle, Z, X, abar, zbar, species, chem_id, net_iso, xa, &
         lgt_0, i_lnE, res(i_lnE), 1.0d-9, 1.0d-9, 40, lgpgas_0 - 0.2d0, &
         arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         lgpgas_res, rho_res, lgr_res, dlnr_dlnp, dlnr_dlnt, &
         res2, dlnd2, dlnt2, d_dxa_dt, calls, ie)
      call emit_hex3(unit_no, 'INV_PTPGAS', 'lnE_nobnd', 'root', ie, lgpgas_res, rho_res, dlnr_dlnp)
      call emit_int3(unit_no, 'INV_PTPGAS', 'lnE_nobnd', 'calls', ie, calls, 0, 0)

      deallocate(chem_id, net_iso, xa, d_dxa, d_dxa_dt)
   end subroutine emit_inverse_pt

end program gen_eos_r2_oracles
