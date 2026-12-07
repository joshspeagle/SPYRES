! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_eos_parity_1505_oracles
!
! Generates `mesa_26_4_1_eos_parity_1505_oracles.tsv` directly from compiled
! upstream Fortran MESA release 26.4.1 (`libeos.a` and dependencies) for
! Round-1 EOS parity (#1505):
!   1. HELM_POLY / HELM_EVAL: all 22 `helm_polynomials` basis/tensor fns,
!      `setup_td_deltas`, `helmeos2aux`, `Get_HELMEOS_Results`,
!      `get_helm_for_eosdt`, `eos_get_helm_results`, `eos_convert_helm_results`.
!   2. GAUSS_FERMI: `dfermi` and `eos_fermi_dirac_integral` (all eta/theta regimes).
!   3. IDEAL / EOS_BLEND: `get_ideal_eos_results`, `get_ideal_for_eosdt`,
!      `get_ideal_alfa`, `is_contained`, `min_distance_to_polygon`, `Do_Blend`.
!   4. CMS: `Get_CMS_alfa` (all 5 branches/axis), `eval_eosCMS_fixed_X`,
!      `include_radiation`, `get_CMS_for_eosdt`, and `eosDT_get` (`use_CMS`).
!   5. PC: `MELANGE9`, `EOSFI8`, `ANHARM8`, `BLIN9`/`BLIN9a`/`BLIN9c`,
!      `ELECT11`/`ELECT11a`/`SOMMERF`, `CHEMFIT`,
!      `pc_support::{get_FITION9, get_FSCRliq8, get_EXCOR7}`, `Get_PC_alfa`,
!      `Get_PC_Results`, `get_PC_for_eosdt`, and `eosDT_get` (`use_PC`).
!   6. SKYE: `skye_coulomb_liquid`, `skye_coulomb_solid`, `nonideal_corrections`,
!      `skye_ideal`, `skye_thermodynamics`, `Get_Skye_EOS_Results`, `get_Skye_for_eosdt`.
!   7. EOSDT / EOSPT / INVERSE / OTHER: `Get_eosDT_Results`,
!      `Test_one_eosDT_component`, `get_level0_for_eosdt`, `get_other_for_eosdt`,
!      `Get1_eosdt_*`, `Get_FreeEOS_alfa`, `get_opal_scvh_alfa_and_partials`,
!      `Get_eosDT_Table_Filenames`, `Do_EoS_Interpolations`, `eosDT_get_T`,
!      `eosDT_get_Rho`, `do_safe_get_Rho_T`, `Get_eosPT_Results`,
!      `Get_PT_Results_using_DT`, `eosPT_get`, `eosPT_get_T`, `get_T`,
!      `get_Pgas`, `do_safe_get_Pgas_T`, `other_eos`, and controls.
! -----------------------------------------------------------------------------
program gen_eos_parity_1505_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
   use const_def, only: dp, arg_not_provided, ln10, crad, mp, kerg
   use const_lib, only: const_init
   use math_lib, only: MATH_BACKEND, math_init, pow, log10, exp10
   use chem_def, only: num_chem_isos
   use chem_lib, only: chem_init, chem_shutdown, chem_get_iso_id, basic_composition_info
   use auto_diff
   use eos_def
   use eos_lib
   use helm_polynomials
   use helm, only: helmeos2, helmeos2aux
   use helm_alloc, only: setup_td_deltas
   use eos_HELM_eval, only: Get_HELM_Results, Get_HELMEOS_Results, do_convert_helm_results, get_helm_for_eosdt
   use gauss_fermi, only: dfermi
   use eos_blend, only: is_contained, min_distance_to_polygon
   use ideal, only: get_ideal_eos_results, get_ideal_alfa, get_ideal_for_eosdt
   use eoscms_eval, only: eosCMS_X_Info, eosCMS_X_data, eosCMS_X_loaded, eosCMS_init, &
      CMS_num_Xs, Get_CMS_alfa, get_CMS_for_eosdt, include_radiation, eval_eosCMS_fixed_X, load_eosCMS_table
   use pc_eos, only: MELANGE9, EOSFI8, FITION9, FSCRliq8, FSCRsol8, ANHARM8, FHARM12, HLfit12, &
      CORMIX, ELECT11, ELECT11a, ELECT11b, SOMMERF, FERMI10, EXCOR7, FERINV7, &
      BLIN9, BLIN9a, BLIN9b, BLIN9c, CHEMFIT
   use pc_support, only: get_FITION9, get_EXCOR7, get_FSCRliq8
   use eospc_eval, only: Get_PC_alfa, get_PC_for_eosdt, Get_PC_Results
   use skye_ideal, only: compute_F_rad, compute_F_ideal_ion, compute_xne, compute_ideal_ele
   use skye_thermodynamics, only: compute_derived_quantities, pack_for_export, thermodynamics_from_free_energy
   use skye_coulomb_liquid, only: classical_ocp_liquid_free_energy, &
      quantum_ocp_liquid_free_energy_correction, ocp_liquid_screening_free_energy_correction, &
      liquid_mixing_rule_correction
   use skye_coulomb_solid, only: ocp_solid_harmonic_free_energy, ocp_solid_anharmonic_free_energy, &
      ocp_solid_screening_free_energy_correction, deltaG_Ogata93, deltaG_PC13, solid_mixing_rule_correction
   use skye_coulomb, only: nonideal_corrections
   use skye, only: Get_Skye_EOS_Results, Get_Skye_alfa, Get_Skye_alfa_simple, get_Skye_for_eosdt
   use eosdt_support, only: Do_EoS_Interpolations, Do_Blend
   use eosdt_load_tables, only: Get_eosDT_Table_Filenames, Load1_eosDT_Table
   use eosdt_eval, only: Test_one_eosDT_component, get_other_for_eosdt, get_level0_for_eosdt, &
      Get_eosDT_Results, get1_for_eosdt, Get1_eosdt_Results, Get1_eosdt_XTable_Results, &
      Get1_eosdt_for_X, Get_FreeEOS_alfa, get_HELM_alfa, get_opal_scvh_alfa_and_partials, &
      combine_for_eosdt, do_safe_get_Rho_T, dt_get_Rho => get_Rho, dt_get_T => get_T, &
      get_FreeEOS_for_eosdt, get_opal_scvh_for_eosdt, Locate_logQ, Locate_logT
   use eospt_eval, only: Get_eosPT_Results, get_PT_args, Get_PT_Results_using_DT, &
      pt_get_T => get_T, pt_get_Pgas => get_Pgas, do_safe_get_Pgas_T
   use other_eos, only: null_other_eos_frac, null_other_eos_component, null_other_eos_results
   implicit none

   character(len=512) :: mesa_dir, data_root, out_path, sdk_ver, mesa_ver, fflags_str, arg1
   integer :: ierr, u, rc, nargs

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('ORACLE_DATA_DIR', data_root)
   if (len_trim(data_root) == 0) data_root = mesa_dir
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)

   nargs = command_argument_count()
   arg1 = ''
   if (nargs >= 1) call get_command_argument(1, arg1)
   out_path = arg1
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_eos_parity_1505_oracles.tsv'

   ierr = 0
   call const_init(data_root, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(' ', .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'

   mesa_ver = 'unknown'
   open(newunit=u, file=trim(mesa_dir)//'/data/version_number', status='old', action='read', iostat=ierr)
   if (ierr == 0) then
      read(u, '(A)', iostat=ierr) mesa_ver
      close(u)
   end if

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   rc = 0
   write(u, '(A)') '# SPYRES upstream Fortran MESA 26.4.1 EOS #1505 Round-1 parity hex oracles'
   write(u, '(A)') '# mesa_version_number=' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag=26.4.1'
   write(u, '(A)') '# mesa_git_commit=c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version=' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend=' // trim(MATH_BACKEND)
   write(u, '(A)') '# compiler=' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags=' // trim(adjustl(fflags_str))
   write(u, '(A)') '# schema: REC<TAB>section<TAB>case_id<TAB>field<TAB>ierr<TAB>hex0<TAB>hex1<TAB>hex2'
   write(u, '(A)') '# schema_str: STR<TAB>section<TAB>case_id<TAB>field<TAB>ierr<TAB>text'

   call emit_helm_poly_and_eval(u, rc)
   call emit_gauss_fermi_cases(u, rc)
   call emit_ideal_and_blend_cases(u, rc)
   call emit_cms_cases(u, rc)
   call emit_pc_lowlevel_and_highlevel(u, rc)
   call emit_skye_submodules_and_highlevel(u, rc)
   call emit_eosdt_tables_and_blends(u, rc)
   call emit_eospt_and_inverse(u, rc)
   call emit_other_and_controls(u, rc)

   write(u, '(A,I0)') '# record_count=', rc
   close(u)
   call eos_shutdown()
   call chem_shutdown()
   write(*, '(A,I0,A,A)') 'Generated ', rc, ' oracle rows into ', trim(out_path)

contains

   character(len=16) function hex64(x) result(s)
      real(dp), intent(in) :: x
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(s, '(Z16.16)') bits
   end function hex64

   subroutine r3(unit_no, cnt, sec, cid_str, fld, ierr_val, v0, v1, v2)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str, fld
      real(dp), intent(in) :: v0, v1, v2
      write(unit_no, '(A,A1,A,A1,A,A1,A,A1,I0,3(A1,A16))') &
         'REC', char(9), trim(sec), char(9), trim(cid_str), char(9), trim(fld), &
         char(9), ierr_val, char(9), hex64(v0), char(9), hex64(v1), char(9), hex64(v2)
      cnt = cnt + 1
   end subroutine r3

   subroutine r1(unit_no, cnt, sec, cid_str, fld, ierr_val, v0)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str, fld
      real(dp), intent(in) :: v0
      call r3(unit_no, cnt, sec, cid_str, fld, ierr_val, v0, 0.0_dp, 0.0_dp)
   end subroutine r1

   subroutine s1(unit_no, cnt, sec, cid_str, fld, ierr_val, txt)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str, fld, txt
      write(unit_no, '(A,A1,A,A1,A,A1,A,A1,I0,A1,A)') &
         'STR', char(9), trim(sec), char(9), trim(cid_str), char(9), trim(fld), &
         char(9), ierr_val, char(9), trim(txt)
      cnt = cnt + 1
   end subroutine s1

   subroutine rad1(unit_no, cnt, sec, cid_str, fld, ierr_val, ad)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str, fld
      type(auto_diff_real_2var_order1), intent(in) :: ad
      call r3(unit_no, cnt, sec, cid_str, fld, ierr_val, ad% val, ad% d1val1, ad% d1val2)
   end subroutine rad1

   subroutine rad3(unit_no, cnt, sec, cid_str, fld, ierr_val, ad)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str, fld
      type(auto_diff_real_2var_order3), intent(in) :: ad
      call r3(unit_no, cnt, sec, cid_str, trim(fld)//'_d1', ierr_val, ad% val, ad% d1val1, ad% d1val2)
      call r3(unit_no, cnt, sec, cid_str, trim(fld)//'_d2', ierr_val, ad% d2val1, ad% d1val1_d1val2, ad% d2val2)
      call r3(unit_no, cnt, sec, cid_str, trim(fld)//'_d3a', ierr_val, ad% d3val1, ad% d2val1_d1val2, ad% d1val1_d2val2)
      call r1(unit_no, cnt, sec, cid_str, trim(fld)//'_d3b', ierr_val, ad% d3val2)
   end subroutine rad3

   subroutine emit_dxa26(unit_no, cnt, sec, cid_str, ierr_val, nsp, ddxa)
      integer, intent(in) :: unit_no, ierr_val, nsp
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str
      real(dp), intent(in) :: ddxa(nv, nsp)
      integer :: sp, k
      character(len=24) :: fld_name
      do sp = 1, nsp
         do k = 1, 24, 3
            write(fld_name, '(A,I1,A,I2.2)') 'dxa_s', sp, '_c', k
            call r3(unit_no, cnt, sec, cid_str, trim(fld_name), ierr_val, &
               ddxa(k, sp), ddxa(k + 1, sp), ddxa(k + 2, sp))
         end do
         write(fld_name, '(A,I1,A)') 'dxa_s', sp, '_c25'
         call r3(unit_no, cnt, sec, cid_str, trim(fld_name), ierr_val, &
            ddxa(25, sp), ddxa(26, sp), 0.0_dp)
      end do
   end subroutine emit_dxa26

   subroutine emit_res26(unit_no, cnt, sec, cid_str, ierr_val, res, dlnd, dlnt)
      integer, intent(in) :: unit_no, ierr_val
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_str
      real(dp), intent(in) :: res(nv), dlnd(nv), dlnt(nv)
      integer :: k
      character(len=16) :: fld_name
      do k = 1, nv
         write(fld_name, '(A,I2.2)') 'ch', k
         call r3(unit_no, cnt, sec, cid_str, trim(fld_name), ierr_val, res(k), dlnd(k), dlnt(k))
      end do
   end subroutine emit_res26

   type(auto_diff_real_2var_order1) function make_o1(v, d1, d2) result(ad)
      real(dp), intent(in) :: v, d1, d2
      ad% val = v
      ad% d1val1 = d1
      ad% d1val2 = d2
   end function make_o1

   type(auto_diff_real_2var_order3) function make_o3(v, d1, d2) result(ad)
      real(dp), intent(in) :: v, d1, d2
      ad = 0.0_dp
      ad% val = v
      ad% d1val1 = d1
      ad% d1val2 = d2
   end function make_o3

   subroutine setup_7sp(cid, niso)
      integer, pointer :: cid(:), niso(:)
      allocate(cid(7), niso(num_chem_isos))
      niso = 0
      cid(1) = chem_get_iso_id('h1');   niso(cid(1)) = 1
      cid(2) = chem_get_iso_id('he4');  niso(cid(2)) = 2
      cid(3) = chem_get_iso_id('c12');  niso(cid(3)) = 3
      cid(4) = chem_get_iso_id('n14');  niso(cid(4)) = 4
      cid(5) = chem_get_iso_id('o16');  niso(cid(5)) = 5
      cid(6) = chem_get_iso_id('ne20'); niso(cid(6)) = 6
      cid(7) = chem_get_iso_id('mg24'); niso(cid(7)) = 7
   end subroutine setup_7sp

   subroutine setup_hhe_sp(cid, niso)
      integer, pointer :: cid(:), niso(:)
      allocate(cid(2), niso(num_chem_isos))
      niso = 0
      cid(1) = chem_get_iso_id('h1');  niso(cid(1)) = 1
      cid(2) = chem_get_iso_id('he4'); niso(cid(2)) = 2
   end subroutine setup_hhe_sp

   subroutine setup_co_sp(cid, niso)
      integer, pointer :: cid(:), niso(:)
      allocate(cid(2), niso(num_chem_isos))
      niso = 0
      cid(1) = chem_get_iso_id('c12'); niso(cid(1)) = 1
      cid(2) = chem_get_iso_id('o16'); niso(cid(2)) = 2
   end subroutine setup_co_sp

   ! -------------------------------------------------------------------------
   ! Section 1: helm_polynomials + helm_alloc + helmeos2aux + eos_HELM_eval
   ! -------------------------------------------------------------------------
   subroutine emit_helm_poly_and_eval(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: zs(6), fi(36), nan_v, pinf_v, neg0_v
      real(dp) :: z, helm_res(num_helm_results)
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), dabar(nv), dzbar(nv)
      real(dp) :: ddxa_26(nv, 7), xa(7), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: rho, t, lrho, lt
      integer, pointer :: cid(:), niso(:)
      integer :: eh, ierr_loc, k
      logical :: off_t, skip
      type(Helm_Table), pointer :: ht
      type(EoS_General_Info), pointer :: rq
      character(len=12) :: ztags(6)

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      neg0_v = -0.0_dp

      zs = [0.0_dp, neg0_v, 0.37_dp, 1.0_dp, nan_v, pinf_v]
      ztags = [character(len=12) :: 'z_0', 'z_neg0', 'z_0p37', 'z_1', 'z_nan', 'z_pinf']
      do k = 1, 6
         z = zs(k)
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'psi0_2', 0, psi0(z), psi1(z), psi2(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'dpsi0_2', 0, dpsi0(z), dpsi1(z), dpsi2(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'ddpsi0_2', 0, ddpsi0(z), ddpsi1(z), ddpsi2(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'dddpsi0_2', 0, dddpsi0(z), dddpsi1(z), dddpsi2(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'xpsi01_xd0', 0, xpsi0(z), xpsi1(z), xdpsi0(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'xd1_xdd01', 0, xdpsi1(z), xddpsi0(z), xddpsi1(z))
         call r3(unit_no, cnt, 'HELM_POLY', trim(ztags(k)), 'xddd01', 0, xdddpsi0(z), xdddpsi1(z), 0.0_dp)
      end do

      do k = 1, 36
         fi(k) = sin(real(k, dp) * 0.71_dp) * (real(k, dp) + 0.5_dp)
      end do
      call r3(unit_no, cnt, 'HELM_POLY', 'tensor_h5_h3', 'h5_h3', 0, &
         h5(1, 1, fi, 0.31_dp, 0.12_dp, -0.04_dp, 0.69_dp, -0.17_dp, 0.03_dp, &
                      0.41_dp, 0.08_dp, -0.02_dp, 0.59_dp, -0.11_dp, 0.05_dp), &
         h3(1, 1, fi, 0.31_dp, 0.12_dp, 0.69_dp, -0.17_dp, 0.41_dp, 0.08_dp, 0.59_dp, -0.11_dp), &
         0.0_dp)

      ! Verify setup_td_deltas on eos_ht
      ht => eos_ht
      call setup_td_deltas(ht, ht% imax, ht% jmax)
      call r3(unit_no, cnt, 'HELM_ALLOC', 'deltas_1', 'dt_dd', 0, ht% dt_sav(1), ht% dd_sav(1), ht% dt3i_sav(1))
      call r3(unit_no, cnt, 'HELM_ALLOC', 'deltas_end', 'dt_dd', 0, &
         ht% dt_sav(ht% jmax - 1), ht% dd_sav(ht% imax - 1), ht% dd3i_sav(ht% imax - 1))

      ! helmeos2aux direct regime checks
      helm_res = 0.0_dp
      call helmeos2aux(1.0d8, 8.0_dp, 1.0d4, 4.0_dp, 12.0_dp, 6.0_dp, -1.0d99, -1.0d99, &
         helm_res, .true., .true., .false., off_t, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'aux_nom_rad_ep', 'p_e_s', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))
      call r3(unit_no, cnt, 'HELM_EVAL', 'aux_nom_rad_ep', 'gam1_nabad_eta', ierr_loc, &
         helm_res(h_gam1), helm_res(h_nabad), helm_res(h_etaele))

      helm_res = 0.0_dp
      call helmeos2aux(1.0d8, 8.0_dp, 1.0d4, 4.0_dp, 12.0_dp, 6.0_dp, -1.0d99, -1.0d99, &
         helm_res, .true., .false., .true., off_t, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'aux_norad_skip_ep', 'p_e_s', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_stot))

      helm_res = 42.0_dp
      call helmeos2aux(1.0d2, 2.0_dp, 1.0d-20, -20.0_dp, 1.0_dp, 1.0_dp, -1.0d99, -1.0d99, &
         helm_res, .false., .true., .false., off_t, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'aux_off_table', 'off_p_h1', ierr_loc, &
         merge(1.0_dp, 0.0_dp, off_t), helm_res(h_ptot), helm_res(1))

      helm_res = 0.0_dp
      call helmeos2aux(1.0d7, 7.0_dp, 1.0d2, 2.0_dp, -1.0_dp, 1.0_dp, -1.0d99, -1.0d99, &
         helm_res, .true., .true., .false., off_t, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'aux_neg_abar', 'off_p', ierr_loc, &
         merge(1.0_dp, 0.0_dp, off_t), helm_res(h_ptot), 0.0_dp)

      ! Get_HELMEOS_Results + get_helm_for_eosdt + eos_get_helm_results + eos_convert_helm_results
      call setup_7sp(cid, niso)
      xa = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      rho = 1.0d4; lrho = 4.0_dp; t = 1.0d8; lt = 8.0_dp

      res = -5.0_dp; dlnd = -5.0_dp; dlnt = -5.0_dp; dabar = 1.0_dp; dzbar = 2.0_dp; helm_res = 0.0_dp
      call Get_HELMEOS_Results(rq, z_c, abar, zbar, rho, lrho, t, lt, &
         res, dlnd, dlnt, dabar, dzbar, helm_res, off_t, ierr_loc)
      call emit_res26(unit_no, cnt, 'HELM_EVAL', 'get_helmeos_nom', ierr_loc, res, dlnd, dlnt)
      call r3(unit_no, cnt, 'HELM_EVAL', 'get_helmeos_nom', 'dabar_dzbar_lne', ierr_loc, &
         dabar(i_lnE), dzbar(i_lnE), dabar(i_lnPgas))

      ! eos_get_helm_results & eos_convert_helm_results
      res = -9.0_dp; dlnd = -9.0_dp; dlnt = -9.0_dp; dabar = -9.0_dp; dzbar = -9.0_dp; helm_res = 0.0_dp
      call eos_get_helm_results(x_c, abar, zbar, rho, lrho, t, lt, 1.0d20, 1.0d20, .true., .true., &
         helm_res, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'eos_get_helm_nom', 'ptot_xne', ierr_loc, &
         helm_res(h_ptot), helm_res(h_xne), helm_res(h_etot))
      call eos_convert_helm_results(helm_res, z_c, x_c, abar, zbar, rho, t, .false., &
         res, dlnd, dlnt, dabar, dzbar, ierr_loc)
      call emit_res26(unit_no, cnt, 'HELM_EVAL', 'convert_helm_full', ierr_loc, res, dlnd, dlnt)
      res = -9.0_dp; dlnd = -9.0_dp; dlnt = -9.0_dp; dabar = -9.0_dp; dzbar = -9.0_dp
      call eos_convert_helm_results(helm_res, z_c, x_c, abar, zbar, rho, t, .true., &
         res, dlnd, dlnt, dabar, dzbar, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'convert_helm_basic', 'pgas_e_frac', ierr_loc, &
         res(i_lnPgas), res(i_lnE), res(i_frac_HELM))

      ! get_helm_for_eosdt on-table and off-table
      res = -3.0_dp; dlnd = -3.0_dp; dlnt = -3.0_dp; ddxa_26 = -3.0_dp
      call get_helm_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         rho, lrho, t, lt, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'HELM_EVAL', 'for_eosdt_on', ierr_loc, res, dlnd, dlnt)
      call r3(unit_no, cnt, 'HELM_EVAL', 'for_eosdt_on', 'ddxa1_skip', ierr_loc, &
         ddxa_26(i_lnPgas, 1), ddxa_26(i_lnE, 1), merge(1.0_dp, 0.0_dp, skip))

      res = 7.0_dp; dlnd = 7.0_dp; dlnt = 7.0_dp; ddxa_26 = 7.0_dp
      call get_helm_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         1.0d-20, -20.0_dp, 1.0d2, 2.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EVAL', 'for_eosdt_off', 'skip_pgas_frac', ierr_loc, &
         merge(1.0_dp, 0.0_dp, skip), res(i_lnPgas), res(i_frac_HELM))

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_helm_poly_and_eval

   ! -------------------------------------------------------------------------
   ! Section 2: gauss_fermi::dfermi + eos_fermi_dirac_integral
   ! -------------------------------------------------------------------------
   subroutine emit_gauss_fermi_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: dks(4), etas(9), thetas(4), fd, fde, fdt, fd2, fde2, fdt2
      integer :: ik, ie, it
      character(len=48) :: cid_str

      dks = [-0.5_dp, 0.5_dp, 1.5_dp, 2.5_dp]
      ! Covers eta1 <= 50, eta1 > 50, and (x - eta) >= 100 / (xsq - eta) >= 100
      etas = [-15.0_dp, -5.0_dp, -1.0_dp, 0.0_dp, 3.3609_dp, 15.0_dp, 100.0_dp, 600.0_dp, -150.0_dp]
      thetas = [1.0d-6, 1.0d-2, 0.5_dp, 10.0_dp]

      do ik = 1, 4
         do ie = 1, 9
            do it = 1, 4
               call dfermi(dks(ik), etas(ie), thetas(it), fd, fde, fdt)
               call eos_fermi_dirac_integral(dks(ik), etas(ie), thetas(it), fd2, fde2, fdt2)
               write(cid_str, '(A,I1,A,I1,A,I1)') 'k', ik, '_e', ie, '_t', it
               call r3(unit_no, cnt, 'FERMI', trim(cid_str), 'dfermi', 0, fd, fde, fdt)
               call r3(unit_no, cnt, 'FERMI', trim(cid_str), 'lib', 0, fd2, fde2, fdt2)
            end do
         end do
      end do
   end subroutine emit_gauss_fermi_cases

   ! -------------------------------------------------------------------------
   ! Section 3: ideal + eos_blend + eosdt_support::Do_Blend
   ! -------------------------------------------------------------------------
   subroutine emit_ideal_and_blend_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, k
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      real(dp) :: xa(7), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_26(nv, 7)
      real(dp) :: r1v(nv), d1v(nv), t1v(nv), x1v(nv, 7), r2v(nv), d2v(nv), t2v(nv), x2v(nv, 7)
      real(dp) :: alfa, dat, dar
      logical :: skip, cont
      real(dp) :: poly(4, 2), poly_cw(4, 2), poly_tri_ccw(3, 2), poly_tri_cw(3, 2), pts(9, 2)
      real(dp) :: skye_bounds(8, 2), poly_obl(3, 2), abar_s, zbar_s, rho_ion_l, t_ion_l, skye_w
      real(dp) :: rad_log_s, skye_pts(4, 2), obl_pts(2, 2)
      type(auto_diff_real_2var_order1) :: p_ad(2), d_ad, a_ad

      call setup_7sp(cid, niso)
      xa = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      ! 1. get_ideal_eos_results & get_ideal_for_eosdt (including trace species cut 1e-10)
      xa(7) = 1.0d-12; xa(6) = 1.0d-10; xa(1) = xa(1) + 0.003_dp - 1.0d-12 - 1.0d-10
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)
      res = -4.0_dp; dlnd = -4.0_dp; dlnt = -4.0_dp; ddxa_26 = -4.0_dp
      call get_ideal_eos_results(rq, z_c, x_c, abar, zbar, 1.0d-10, -10.0_dp, 5.0d3, log10(5.0d3), &
         7, cid, xa, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_res26(unit_no, cnt, 'IDEAL', 'trace_cut_res', ierr_loc, res, dlnd, dlnt)

      res = -4.0_dp; dlnd = -4.0_dp; dlnt = -4.0_dp; ddxa_26 = -4.0_dp
      call get_ideal_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         1.0d-18, -18.0_dp, 1.0d4, 4.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'IDEAL', 'ultra_low_rho', ierr_loc, res, dlnd, dlnt)

      ! Deferred #1273: get_ideal_alfa leaves intent(out) ierr unassigned;
      ! record MESA output while Rust asserts explicit rejection.
      ierr_loc = 0
      call get_ideal_alfa(rq, -13.0_dp, 3.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'IDEAL', 'alfa_pure_ideal', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call get_ideal_alfa(rq, -11.5_dp, 3.5_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'IDEAL', 'alfa_blend', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call get_ideal_alfa(rq, 0.0_dp, 6.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'IDEAL', 'alfa_helm', 'alfa', ierr_loc, alfa, dat, dar)

      ! eosDT_get reaching ideal and HELM-ideal boundary blend (default tables + low rho/T)
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26(1:2, 1:7) = 0.0_dp
      call eosDT_get(eh, 7, cid, niso, xa, 1.0d-13, -13.0_dp, 1.0d3, 3.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_res26(unit_no, cnt, 'IDEAL', 'eosdt_pure_ideal', ierr_loc, res, dlnd, dlnt)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26(1:2, 1:7) = 0.0_dp
      call eosDT_get(eh, 7, cid, niso, xa, exp10(-11.5_dp), -11.5_dp, exp10(3.2_dp), 3.2_dp, &
         res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_res26(unit_no, cnt, 'IDEAL', 'eosdt_ideal_blend', ierr_loc, res, dlnd, dlnt)

      ! 2. eos_blend: is_contained + min_distance_to_polygon across all 4 quadrants,
      ! CW/CCW winding jumps (-2, -1, 0, +1, +2), and segment projection lambdas (<0, 0..1, >1)
      poly(:, 1) = [1.0_dp, -1.0_dp, -1.0_dp, 1.0_dp]
      poly(:, 2) = [1.0_dp, 1.0_dp, -1.0_dp, -1.0_dp]
      poly_cw(:, 1) = [1.0_dp, 1.0_dp, -1.0_dp, -1.0_dp]
      poly_cw(:, 2) = [1.0_dp, -1.0_dp, -1.0_dp, 1.0_dp]

      pts(:, 1) = [0.0_dp, 0.2_dp, -0.5_dp, -0.5_dp, 0.5_dp, 2.0_dp, -2.5_dp, 1.0_dp, 0.0_dp]
      pts(:, 2) = [0.0_dp, 0.3_dp, 0.4_dp, -0.4_dp, -0.4_dp, 0.2_dp, 3.0_dp, -2.5_dp, 1.0_dp]
      do k = 1, 9
         p_ad(1) = make_o1(pts(k, 1), 1.0_dp, 0.0_dp)
         p_ad(2) = make_o1(pts(k, 2), 0.0_dp, 1.0_dp)
         cont = is_contained(4, poly, p_ad)
         d_ad = min_distance_to_polygon(4, poly, p_ad)
         call r3(unit_no, cnt, 'EOS_BLEND', 'ccw_'//achar(48+k), 'dist_cont', 0, &
            d_ad% val, d_ad% d1val1, d_ad% d1val2)
         call r1(unit_no, cnt, 'EOS_BLEND', 'ccw_'//achar(48+k), 'contained', 0, &
            merge(1.0_dp, 0.0_dp, cont))
         cont = is_contained(4, poly_cw, p_ad)
         call r1(unit_no, cnt, 'EOS_BLEND', 'cw_'//achar(48+k), 'contained', 0, &
            merge(1.0_dp, 0.0_dp, cont))
      end do

      ! Triangle crossing opposite quadrants (1 <-> 3) for determinant < 0 and >= 0 branches
      poly_tri_ccw(:, 1) = [1.0_dp, -2.0_dp, 1.0_dp]
      poly_tri_ccw(:, 2) = [1.0_dp, -1.0_dp, -2.0_dp]
      poly_tri_cw(:, 1)  = [1.0_dp, 1.0_dp, -2.0_dp]
      poly_tri_cw(:, 2)  = [1.0_dp, -2.0_dp, -1.0_dp]
      p_ad(1) = make_o1(0.0_dp, 1.0_dp, 0.0_dp)
      p_ad(2) = make_o1(0.0_dp, 0.0_dp, 1.0_dp)
      cont = is_contained(3, poly_tri_ccw, p_ad)
      call r1(unit_no, cnt, 'EOS_BLEND', 'tri_ccw_0', 'contained', 0, merge(1.0_dp, 0.0_dp, cont))
      cont = is_contained(3, poly_tri_cw, p_ad)
      call r1(unit_no, cnt, 'EOS_BLEND', 'tri_cw_0', 'contained', 0, merge(1.0_dp, 0.0_dp, cont))

      ! Generic non-axis-aligned polygons & real Get_Skye_alfa bounds inside skye_blend_width
      ! near edges 2-3, 3-4, and slanted edge 7-8 (S1: catches interior projection regrouping)
      abar_s = 13.71_dp; zbar_s = 6.83_dp; skye_w = 0.1_dp
      t_ion_l = max(7.3_dp, log10(1.0d5 * zbar_s * zbar_s)) + skye_w
      rho_ion_l = max(2.3_dp, log10(abar_s * zbar_s * zbar_s * zbar_s)) + skye_w
      rad_log_s = log10(abar_s * mp * crad / (3.0_dp * kerg * (zbar_s + 1.0_dp))) - 6.0_dp
      skye_bounds(1, :) = [eos_ht% logdlo, 8.3_dp]
      skye_bounds(2, :) = [eos_ht% logdlo, t_ion_l]
      skye_bounds(3, :) = [rho_ion_l, t_ion_l]
      skye_bounds(4, :) = [rho_ion_l, eos_ht% logtlo]
      skye_bounds(5, :) = [eos_ht% logdhi, eos_ht% logtlo]
      skye_bounds(6, :) = [eos_ht% logdhi, eos_ht% logthi]
      skye_bounds(7, :) = [3.0_dp * eos_ht% logthi + rad_log_s, eos_ht% logthi]
      skye_bounds(8, :) = [3.0_dp * 8.3_dp + rad_log_s, 8.3_dp]
      skye_pts(1, :) = [0.5_dp * (skye_bounds(7, 1) + skye_bounds(8, 1)) + 0.037_dp, &
                        0.5_dp * (skye_bounds(7, 2) + skye_bounds(8, 2)) - 0.019_dp]
      skye_pts(2, :) = [0.5_dp * (skye_bounds(7, 1) + skye_bounds(8, 1)) - 0.041_dp, &
                        0.5_dp * (skye_bounds(7, 2) + skye_bounds(8, 2)) + 0.023_dp]
      skye_pts(3, :) = [0.37_dp * skye_bounds(2, 1) + 0.63_dp * skye_bounds(3, 1), t_ion_l - 0.031_dp]
      skye_pts(4, :) = [rho_ion_l + 0.027_dp, 0.41_dp * t_ion_l + 0.59_dp * eos_ht% logtlo]
      do k = 1, 4
         p_ad(1) = make_o1(skye_pts(k, 1), 1.0_dp, 0.0_dp)
         p_ad(2) = make_o1(skye_pts(k, 2), 0.0_dp, 1.0_dp)
         cont = is_contained(8, skye_bounds, p_ad)
         d_ad = min_distance_to_polygon(8, skye_bounds, p_ad)
         call r3(unit_no, cnt, 'EOS_BLEND', 'skye_'//achar(48+k), 'dist_cont', 0, &
            d_ad% val, d_ad% d1val1, d_ad% d1val2)
         call r1(unit_no, cnt, 'EOS_BLEND', 'skye_'//achar(48+k), 'contained', 0, &
            merge(1.0_dp, 0.0_dp, cont))
      end do

      poly_obl(1, :) = [-1.37_dp, 0.83_dp]
      poly_obl(2, :) = [ 2.19_dp, -1.71_dp]
      poly_obl(3, :) = [-0.43_dp, -2.11_dp]
      obl_pts(1, :) = [0.31_dp, -0.27_dp]
      obl_pts(2, :) = [0.37_dp, -0.49_dp]
      do k = 1, 2
         p_ad(1) = make_o1(obl_pts(k, 1), 1.0_dp, 0.0_dp)
         p_ad(2) = make_o1(obl_pts(k, 2), 0.0_dp, 1.0_dp)
         cont = is_contained(3, poly_obl, p_ad)
         d_ad = min_distance_to_polygon(3, poly_obl, p_ad)
         call r3(unit_no, cnt, 'EOS_BLEND', 'obl_'//achar(48+k), 'dist_cont', 0, &
            d_ad% val, d_ad% d1val1, d_ad% d1val2)
         call r1(unit_no, cnt, 'EOS_BLEND', 'obl_'//achar(48+k), 'contained', 0, &
            merge(1.0_dp, 0.0_dp, cont))
      end do

      ! Do_Blend (linear_blend = .true. and .false.) with full 26x7 d_dxa (N3)
      do k = 1, nv
         r1v(k) = 1.0_dp + 0.1_dp * real(k, dp)
         d1v(k) = 0.05_dp * real(k, dp)
         t1v(k) = -0.03_dp * real(k, dp)
         r2v(k) = 2.0_dp - 0.07_dp * real(k, dp)
         d2v(k) = -0.02_dp * real(k, dp)
         t2v(k) = 0.09_dp * real(k, dp)
      end do
      x1v = 0.25_dp; x2v = -0.75_dp
      alfa = 0.37_dp; dat = 0.15_dp; dar = -0.22_dp

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call Do_Blend(rq, 7, 1.0d2, 2.0_dp, 1.0d7, 7.0_dp, alfa, dat, dar, .false., &
         r1v, d1v, t1v, x1v, r2v, d2v, t2v, x2v, res, dlnd, dlnt, ddxa_26)
      call emit_res26(unit_no, cnt, 'EOS_BLEND', 'do_blend_quintic', 0, res, dlnd, dlnt)
      call emit_dxa26(unit_no, cnt, 'EOS_BLEND', 'do_blend_quintic', 0, 7, ddxa_26)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call Do_Blend(rq, 7, 1.0d2, 2.0_dp, 1.0d7, 7.0_dp, alfa, dat, dar, .true., &
         r1v, d1v, t1v, x1v, r2v, d2v, t2v, x2v, res, dlnd, dlnt, ddxa_26)
      call emit_res26(unit_no, cnt, 'EOS_BLEND', 'do_blend_linear', 0, res, dlnd, dlnt)
      call emit_dxa26(unit_no, cnt, 'EOS_BLEND', 'do_blend_linear', 0, 7, ddxa_26)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_ideal_and_blend_cases

   ! -------------------------------------------------------------------------
   ! Section 4: eoscms_eval
   ! -------------------------------------------------------------------------
   subroutine emit_cms_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, k
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      real(dp) :: alfa, dat, dar, xa2(2), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_2(2, 2), ddxa_26(nv, 2)
      logical :: skip
      real(dp) :: pts(10, 2), act_pts(9, 2)
      type(eosCMS_X_Info), pointer :: cp

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      rq% use_CMS = .true.

      ! 1. Get_CMS_alfa with default (-1 disabled) and active trapezoid thresholds
      pts(:, 1) = [-10.0_dp, -7.5_dp, -5.0_dp, -1.0_dp, 1.0_dp, 3.0_dp, 6.0_dp, 12.0_dp, -4.0_dp, 4.5_dp]
      pts(:, 2) = [ 1.0_dp,   2.2_dp,  3.5_dp,  5.5_dp, 7.2_dp, 8.5_dp, 7.0_dp,  5.0_dp,  6.0_dp, 2.5_dp]
      do k = 1, 10
         call Get_CMS_alfa(rq, pts(k, 1), pts(k, 2), 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
         if (k < 10) then
            call r3(unit_no, cnt, 'CMS', 'alfa_0'//achar(48+k), 'alfa', ierr_loc, alfa, dat, dar)
         else
            call r3(unit_no, cnt, 'CMS', 'alfa_10', 'alfa', ierr_loc, alfa, dat, dar)
         end if
      end do

      rq% logT_min_for_any_CMS = 2.0_dp;   rq% logT_min_for_all_CMS = 2.5_dp
      rq% logT_max_for_all_CMS = 6.5_dp;   rq% logT_max_for_any_CMS = 7.0_dp
      rq% logRho_min_for_any_CMS = -8.0_dp; rq% logRho_min_for_all_CMS = -7.5_dp
      rq% logRho_max_for_all_CMS = 3.0_dp;  rq% logRho_max_for_any_CMS = 3.5_dp
      rq% logQ_min_for_any_CMS = -12.0_dp;  rq% logQ_min_for_all_CMS = -11.0_dp
      rq% logQ_max_for_all_CMS = 4.0_dp;    rq% logQ_max_for_any_CMS = 5.0_dp
      act_pts(:, 1) = [-2.0_dp, -2.0_dp, -2.0_dp, -2.0_dp, -2.0_dp, -8.5_dp, -7.75_dp, 3.25_dp, 4.0_dp]
      act_pts(:, 2) = [ 1.5_dp,  2.25_dp, 4.0_dp,  6.75_dp, 7.5_dp,  4.0_dp,  4.0_dp,  4.0_dp, 4.0_dp]
      do k = 1, 9
         call Get_CMS_alfa(rq, act_pts(k, 1), act_pts(k, 2), 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
         call r3(unit_no, cnt, 'CMS', 'alfa_act_'//achar(48+k), 'alfa', ierr_loc, alfa, dat, dar)
      end do
      call Get_CMS_alfa(rq, -19.0_dp, 2.5_dp, 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'CMS', 'alfa_act_qlo', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_CMS_alfa(rq, -11.5_dp, 6.0_dp, 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'CMS', 'alfa_act_qls', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_CMS_alfa(rq, -1.0_dp, 2.8_dp, 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'CMS', 'alfa_act_qhi', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_CMS_alfa(rq, 0.0_dp, 2.5_dp, 0.0_dp, 1.2_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'CMS', 'alfa_act_qout', 'alfa', ierr_loc, alfa, dat, dar)
      rq% logT_min_for_any_CMS = -1.0_dp;   rq% logT_min_for_all_CMS = -1.0_dp
      rq% logT_max_for_all_CMS = -1.0_dp;   rq% logT_max_for_any_CMS = -1.0_dp
      rq% logRho_min_for_any_CMS = -1.0_dp; rq% logRho_min_for_all_CMS = -1.0_dp
      rq% logRho_max_for_all_CMS = -1.0_dp; rq% logRho_max_for_any_CMS = -1.0_dp
      rq% logQ_min_for_any_CMS = -1.0_dp;   rq% logQ_min_for_all_CMS = -1.0_dp
      rq% logQ_max_for_all_CMS = -1.0_dp;   rq% logQ_max_for_any_CMS = -1.0_dp

      ! 2. eval_eosCMS_fixed_X (iX=1 pure He, iX=2 intermediate/H)
      call eval_eosCMS_fixed_X(1, -1.0_dp, 5.0_dp, res, dlnt, dlnd, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'fixed_ix1_nom', ierr_loc, res, dlnd, dlnt)
      call eval_eosCMS_fixed_X(1, -20.0_dp, 1.0_dp, res, dlnt, dlnd, ierr_loc)
      call r3(unit_no, cnt, 'CMS', 'fixed_ix1_lo', 'ch1', ierr_loc, res(i_lnPgas), dlnd(i_lnPgas), dlnt(i_lnPgas))
      call eval_eosCMS_fixed_X(CMS_num_Xs, 2.0_dp, 6.0_dp, res, dlnt, dlnd, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'fixed_ixlast_nom', ierr_loc, res, dlnd, dlnt)

      ! Verify CMS_X_data axis metadata for 1st table
      cp => eosCMS_X_data(1)
      call r3(unit_no, cnt, 'CMS', 'table_x1', 'meta', 0, cp% logRho_min, cp% logT_min, cp% delta_logRho)

      ! 3. include_radiation directly
      call setup_hhe_sp(cid, niso)
      xa2 = [0.7_dp, 0.3_dp]
      call basic_composition_info(2, cid, xa2, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call include_radiation(0.0_dp, x_c, abar, zbar, 2, cid, niso, xa2, &
         10.0_dp, 1.0_dp, 3.33d7, log10(3.33d7), res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'inc_rad_only', ierr_loc, res, dlnd, dlnt)

      ! 4. get_CMS_for_eosdt (X=0.0, X=0.7, and X-interpolation branches)
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, x_c, abar, zbar, 2, cid, niso, xa2, &
         10.0_dp, 1.0_dp, 1.0d5, 5.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'for_eosdt_hhe', ierr_loc, res, dlnd, dlnt)

      rq% eosDT_use_linear_interp_for_X = .true.
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, x_c, abar, zbar, 2, cid, niso, xa2, &
         10.0_dp, 1.0_dp, 1.0d5, 5.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'for_eosdt_linearX', ierr_loc, res, dlnd, dlnt)
      rq% eosDT_use_linear_interp_for_X = .false.

      rq% CMS_use_fixed_composition = .true.
      rq% CMS_fixed_composition_index = 4
      rq% include_radiation = .false.
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, x_c, abar, zbar, 2, cid, niso, xa2, &
         10.0_dp, 1.0_dp, 1.0d5, 5.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'for_eosdt_fixed_norad', ierr_loc, res, dlnd, dlnt)
      rq% CMS_use_fixed_composition = .false.
      rq% CMS_fixed_composition_index = -1
      rq% include_radiation = .true.

      ! eosDT_get with use_CMS = .true. across pure CMS + CMS/HELM blend + Z>max_Z skip
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_2 = 0.0_dp
      call eosDT_get(eh, 2, cid, niso, xa2, 10.0_dp, 1.0_dp, 1.0d5, 5.0_dp, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'eosdt_pure_cms', ierr_loc, res, dlnd, dlnt)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_2 = 0.0_dp
      call eosDT_get(eh, 2, cid, niso, xa2, 1.0d4, 4.0_dp, 1.0d7, 7.0_dp, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'CMS', 'eosdt_cms_helm_blend', ierr_loc, res, dlnd, dlnt)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_cms_cases

   ! -------------------------------------------------------------------------
   ! Section 5: pc_eos + pc_support + eospc_eval + eosDT_get(use_PC=.true.)
   ! -------------------------------------------------------------------------
   subroutine emit_pc_lowlevel_and_highlevel(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, liqsol, k, nsp
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      real(dp) :: ay3(3), az3(3), am3(3), xa7(7), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: zm, cmim, z2m, alfa, dat, dar
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_2(2, 7), ddxa_26(nv, 7)
      logical :: skip
      type(auto_diff_real_2var_order1) :: rho, temp, prad, dens, gami, chi, tpt, pnkt, unkt, snk, cvnkt, chir, chit
      type(auto_diff_real_2var_order1) :: rs, fc1, uc1, pc1, sc1, cv1, pdt1, pdr1
      type(auto_diff_real_2var_order1) :: fc2, uc2, pc2, sc2, cv2, pdt2, pdr2
      type(auto_diff_real_2var_order1) :: fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht
      type(auto_diff_real_2var_order1) :: cmu1, cmudr, cmudt, cmudtt, fah, uah, pah, cvah, pdtah, pdrah
      type(auto_diff_real_2var_order1) :: w0, w0x, w0t, w0xx, w0tt, w0xt, w1, w1x, w1t, w1xx, w1tt, w1xt
      type(auto_diff_real_2var_order1) :: w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt
      real(dp) :: f_v, df_r, df_g, u_v, du_r, du_g, p_v, dp_r, dp_g
      real(dp) :: cv_v, dcv_r, dcv_g, pt_v, dpt_r, dpt_g, pr_v, dpr_r, dpr_g
      real(dp) :: fi, dfi, ui, dui, pi_v, dpi, cvi, dcvi, pti, dpti, pri, dpri

      ! 1. MELANGE9: liquid, crystal blend, pure solid
      ay3 = [0.5_dp, 0.49_dp, 0.01_dp]
      az3 = [6.0_dp, 8.0_dp, 10.0_dp]
      am3 = [12.0_dp, 16.0_dp, 20.0_dp]
      rho = make_o1(1.0d6, 0.0_dp, 1.0_dp)
      temp = make_o1(1.0d8 * 1.0d-6 / 0.3157746_dp, 1.0_dp, 0.0_dp)
      call MELANGE9(3, ay3, az3, am3, rho, temp, 175.0_dp, 210.0_dp, prad, dens, zm, cmim, z2m, gami, chi, tpt, &
         liqsol, pnkt, unkt, snk, cvnkt, chir, chit, ierr_loc)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_liq', 'pnkt', ierr_loc, pnkt)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_liq', 'unkt', ierr_loc, unkt)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_liq', 'snk', ierr_loc, snk)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_liq', 'chir', ierr_loc, chir)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_liq', 'chit', ierr_loc, chit)

      temp = make_o1(1.0d6 * 1.0d-6 / 0.3157746_dp, 1.0_dp, 0.0_dp)
      call MELANGE9(3, ay3, az3, am3, rho, temp, 175.0_dp, 210.0_dp, prad, dens, zm, cmim, z2m, gami, chi, tpt, &
         liqsol, pnkt, unkt, snk, cvnkt, chir, chit, ierr_loc)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_sol', 'pnkt', ierr_loc, pnkt)
      call rad1(unit_no, cnt, 'PC_CORE', 'melange_sol', 'cv', ierr_loc, cvnkt)

      ! 2. EOSFI8 (liqsol=0 & 1), ANHARM8, CHEMFIT
      rs = make_o1(0.05_dp, 0.0_dp, 1.0_dp)
      gami = make_o1(15.0_dp, 1.0_dp, 0.0_dp)
      call EOSFI8(0, 12.0_dp, 6.0_dp, rs, gami, fc1, uc1, pc1, sc1, cv1, pdt1, pdr1, &
         fc2, uc2, pc2, sc2, cv2, pdt2, pdr2, ierr_loc)
      call rad1(unit_no, cnt, 'PC_CORE', 'eosfi8_liq', 'fc1', ierr_loc, fc1)
      call rad1(unit_no, cnt, 'PC_CORE', 'eosfi8_liq', 'fc2', ierr_loc, fc2)
      gami = make_o1(220.0_dp, 1.0_dp, 0.0_dp)
      call EOSFI8(1, 12.0_dp, 6.0_dp, rs, gami, fc1, uc1, pc1, sc1, cv1, pdt1, pdr1, &
         fc2, uc2, pc2, sc2, cv2, pdt2, pdr2, ierr_loc)
      call rad1(unit_no, cnt, 'PC_CORE', 'eosfi8_sol', 'fc1', ierr_loc, fc1)
      call rad1(unit_no, cnt, 'PC_CORE', 'eosfi8_sol', 'sc2', ierr_loc, sc2)

      tpt = make_o1(1.2_dp, 1.0_dp, 0.0_dp)
      call ANHARM8(gami, tpt, fah, uah, pah, cvah, pdtah, pdrah)
      call rad1(unit_no, cnt, 'PC_CORE', 'anharm8', 'fah', 0, fah)
      call rad1(unit_no, cnt, 'PC_CORE', 'anharm8', 'cvah', 0, cvah)

      dens = make_o1(1.0d4, 0.0_dp, 1.0_dp)
      temp = make_o1(50.0_dp, 1.0_dp, 0.0_dp)
      call CHEMFIT(dens, temp, chi)
      call rad1(unit_no, cnt, 'PC_CORE', 'chemfit', 'chi', 0, chi)

      ! 3. BLIN9 (all 3 chi branches + nonrel vs rel BLIN9c), BLIN9a, ELECT11 (all 3), ELECT11a, SOMMERF
      temp = make_o1(1.0d-3, 1.0_dp, 0.0_dp)
      chi = make_o1(-2.0_dp, 0.0_dp, 1.0_dp)
      call BLIN9(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'blin9_small', 'w0', 0, w0)
      call BLIN9a(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'blin9a_dir', 'w2', 0, w2)
      chi = make_o1(5.0_dp, 0.0_dp, 1.0_dp)
      call BLIN9(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'blin9_mid', 'w0', 0, w0)
      chi = make_o1(50.0_dp, 0.0_dp, 1.0_dp)
      call BLIN9(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'blin9_large_nr', 'w0', 0, w0)
      temp = make_o1(0.1_dp, 1.0_dp, 0.0_dp); chi = make_o1(50.0_dp, 0.0_dp, 1.0_dp)
      call BLIN9c(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'blin9c_rel', 'w0', 0, w0)

      ! ELECT11 (low, blend, high) + ELECT11a + SOMMERF
      temp = make_o1(1.0d-2, 1.0_dp, 0.0_dp); chi = make_o1(2.0_dp, 0.0_dp, 1.0_dp)
      call ELECT11(temp, chi, dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht)
      call rad1(unit_no, cnt, 'PC_CORE', 'elect11_lo', 'pe', 0, pe)
      call ELECT11a(temp, chi, dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht)
      call rad1(unit_no, cnt, 'PC_CORE', 'elect11a_dir', 'fe', 0, fe)
      chi = make_o1(28.0_dp, 0.0_dp, 1.0_dp)
      call ELECT11(temp, chi, dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht)
      call rad1(unit_no, cnt, 'PC_CORE', 'elect11_mid', 'dens', 0, dens)
      chi = make_o1(100.0_dp, 0.0_dp, 1.0_dp)
      call ELECT11(temp, chi, dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht)
      call rad1(unit_no, cnt, 'PC_CORE', 'elect11_hi', 'dens', 0, dens)
      call SOMMERF(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'sommerf_dir', 'w0', 0, w0)
      call SOMMERF(make_o1(1.0d-10, 1.0_dp, 0.0_dp), make_o1(1.0_dp, 0.0_dp, 1.0_dp), &
         w0, w0x, w0t, w0xx, w0tt, w0xt, w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC_CORE', 'sommerf_small_x0', 'w0', 0, w0)

      ! 4. pc_support: get_FITION9 (low, in, high), get_FSCRliq8 (in, out)
      call get_FITION9(1.0_dp, fi, dfi, ui, dui, pi_v, dpi, cvi, dcvi, pti, dpti, pri, dpri, skip, ierr_loc)
      call r3(unit_no, cnt, 'PC_SUP', 'fition9_in', 'f_df_u', ierr_loc, fi, dfi, ui)
      call get_FITION9(1.0d-5, fi, dfi, ui, dui, pi_v, dpi, cvi, dcvi, pti, dpti, pri, dpri, skip, ierr_loc)
      call r1(unit_no, cnt, 'PC_SUP', 'fition9_lo', 'skip', ierr_loc, merge(1.0_dp, 0.0_dp, skip))
      call get_FITION9(1.0d8, fi, dfi, ui, dui, pi_v, dpi, cvi, dcvi, pti, dpti, pri, dpri, skip, ierr_loc)
      call r1(unit_no, cnt, 'PC_SUP', 'fition9_hi', 'skip', ierr_loc, merge(1.0_dp, 0.0_dp, skip))

      call get_FSCRliq8(6, 0.1_dp, 1.0_dp, f_v, df_r, df_g, u_v, du_r, du_g, &
         p_v, dp_r, dp_g, cv_v, dcv_r, dcv_g, pt_v, dpt_r, dpt_g, pr_v, dpr_r, dpr_g, skip, ierr_loc)
      call r3(unit_no, cnt, 'PC_SUP', 'fscr8_in', 'f_dr_dg', ierr_loc, f_v, df_r, df_g)
      call get_FSCRliq8(6, 1.0d5, 1.0_dp, f_v, df_r, df_g, u_v, du_r, du_g, &
         p_v, dp_r, dp_g, cv_v, dcv_r, dcv_g, pt_v, dpt_r, dpt_g, pr_v, dpr_r, dpr_g, skip, ierr_loc)
      call r1(unit_no, cnt, 'PC_SUP', 'fscr8_out', 'skip', ierr_loc, merge(1.0_dp, 0.0_dp, skip))

      ! 5. Get_PC_alfa (Gamma limit vs T limit, all branches) + Get_PC_Results + get_PC_for_eosdt + eosDT_get(use_PC)
      call setup_7sp(cid, niso)
      xa7 = [0.0_dp, 0.02_dp, 0.49_dp, 0.0_dp, 0.49_dp, 0.0_dp, 0.0_dp]
      call basic_composition_info(7, cid, xa7, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      rq% use_PC = .true.

      ! Gamma limit = .true. (default)
      call Get_PC_alfa(rq, 0.0_dp, 7.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_gam_helm', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 6.0_dp, 6.5_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_gam_pc', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 6.0_dp, 8.2_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_gam_blend_ge', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 3.0_dp, 6.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_gam_blend_rho', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 2.9_dp, 7.8_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_gam_blend_t_rho', 'alfa', ierr_loc, alfa, dat, dar)

      ! Gamma limit = .false.
      rq% PC_use_Gamma_limit_instead_of_T = .false.
      call Get_PC_alfa(rq, 0.0_dp, 7.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_t_helm', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 6.0_dp, 6.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_t_pc', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 6.0_dp, 8.2_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_t_blend_t', 'alfa', ierr_loc, alfa, dat, dar)
      call Get_PC_alfa(rq, 3.0_dp, 6.0_dp, z_c, abar, zbar, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'PC_HI', 'alfa_t_blend_rho', 'alfa', ierr_loc, alfa, dat, dar)
      rq% PC_use_Gamma_limit_instead_of_T = .true.

      ! Get_PC_Results (liquid, blend, solid, norad) + get_PC_for_eosdt
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call Get_PC_Results(rq, z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d6, 6.0_dp, 1.0d8, 8.0_dp, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_res26(unit_no, cnt, 'PC_HI', 'results_liq', ierr_loc, res, dlnd, dlnt)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call Get_PC_Results(rq, z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d6, 6.0_dp, 1.2d6, log10(1.2d6), res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_res26(unit_no, cnt, 'PC_HI', 'results_melt_blend', ierr_loc, res, dlnd, dlnt)

      rq% include_radiation = .false.
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call get_PC_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d7, 7.0_dp, 5.0d5, log10(5.0d5), 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'PC_HI', 'for_eosdt_sol_norad', ierr_loc, res, dlnd, dlnt)
      rq% include_radiation = .true.

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_2 = 0.0_dp
      call eosDT_get(eh, 7, cid, niso, xa7, 1.0d6, 6.0_dp, 1.0d7, 7.0_dp, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'PC_HI', 'eosdt_pure_pc', ierr_loc, res, dlnd, dlnt)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_pc_lowlevel_and_highlevel

   ! -------------------------------------------------------------------------
   ! Section 6: skye submodules + Get_Skye_EOS_Results + get_Skye_for_eosdt
   ! -------------------------------------------------------------------------
   subroutine emit_skye_submodules_and_highlevel(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      real(dp) :: xa2(2), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: ay2(2), az2(2), am2(2), acmi2(2), a2(2)
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_26(nv, 2)
      logical :: skip
      character(len=128) :: rule_str
      type(auto_diff_real_2var_order3) :: t_ad, d_ad, g_ad, tpt_ad, rs_ad, ge_ad, df_ad, phase_ad, ldt_ad, ldr_ad
      type(auto_diff_real_2var_order3) :: fion_ad, fele_ad, eta_ad, xne_ad, f_tot, s_ad, e_ad, p_ad
      type(auto_diff_real_2var_order3) :: cv_ad, cp_ad, chit_ad, chid_ad, gam1_ad, gam2_ad, gam3_ad, nabad_ad, cs_ad
      type(Helm_Table), pointer :: ht

      t_ad = make_o3(1.0d7, 1.0_dp, 0.0_dp)
      d_ad = make_o3(1.0d4, 0.0_dp, 1.0_dp)

      ! 1. skye_coulomb_liquid
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'classical_ocp', 'f', 0, &
         classical_ocp_liquid_free_energy(make_o3(15.0_dp, 1.0_dp, 0.0_dp)))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'quantum_ocp', 'f', 0, &
         quantum_ocp_liquid_free_energy_correction(make_o3(2.5_dp, 1.0_dp, 0.0_dp)))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_co', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(0.05_dp, 0.0_dp, 1.0_dp), make_o3(2.0_dp, 1.0_dp, 0.0_dp), &
            7.0_dp, 50.0_dp, 134.8199_dp, 25.9073_dp, 163.65_dp))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_tiny_rs', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(1.0d-12, 0.0_dp, 1.0_dp), make_o3(0.5_dp, 1.0_dp, 0.0_dp), &
            1.5_dp, 2.5_dp, 3.328_dp, 2.087_dp, 0.0_dp))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_z0', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(0.05_dp, 0.0_dp, 1.0_dp), make_o3(2.0_dp, 1.0_dp, 0.0_dp), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_d1_c12', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(0.05_dp, 0.0_dp, 1.0_dp), make_o3(2.0_dp, 1.0_dp, 0.0_dp), &
            6.0_dp, 36.0_dp, pow(6.0_dp, 2.5_dp), pow(6.0_dp, 5.0_dp/3.0_dp), 6.0_dp*pow(7.0_dp, 1.5_dp)))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_case_con', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(0.073_dp, 0.0_dp, 1.0_dp), make_o3(3.17_dp, 1.0_dp, 0.0_dp), &
            8.98_dp, 82.44_dp, 251.50853917891823_dp, 39.28653046765218_dp, 293.32110440053674_dp))
      call rad3(unit_no, cnt, 'SKYE_LIQ', 'mix_case_he_co', 'f', 0, &
         liquid_mixing_rule_correction(make_o3(0.19_dp, 0.0_dp, 1.0_dp), make_o3(1.43_dp, 1.0_dp, 0.0_dp), &
            6.42_dp, 44.28_dp, 117.99261224098453_dp, 23.145146322143844_dp, 144.0487924662506_dp))

      ! 2. skye_coulomb_solid
      g_ad = make_o3(200.0_dp, 0.0_dp, 1.0_dp)
      call rad3(unit_no, cnt, 'SKYE_SOL', 'harm_tiny_tpt', 'f', 0, &
         ocp_solid_harmonic_free_energy(g_ad, make_o3(1.0d-7, 1.0_dp, 0.0_dp)))
      call rad3(unit_no, cnt, 'SKYE_SOL', 'harm_mid_tpt', 'f', 0, &
         ocp_solid_harmonic_free_energy(g_ad, make_o3(0.5_dp, 1.0_dp, 0.0_dp)))
      call rad3(unit_no, cnt, 'SKYE_SOL', 'harm_huge_tpt', 'f', 0, &
         ocp_solid_harmonic_free_energy(g_ad, make_o3(2.0d5, 1.0_dp, 0.0_dp)))
      call rad3(unit_no, cnt, 'SKYE_SOL', 'anharm', 'f', 0, &
         ocp_solid_anharmonic_free_energy(g_ad, make_o3(1.2_dp, 1.0_dp, 0.0_dp)))
      call r3(unit_no, cnt, 'SKYE_SOL', 'deltaG_funcs', 'ogata_pc', 0, &
         deltaG_Ogata93(0.4_dp, 1.333_dp), deltaG_PC13(0.4_dp, 1.333_dp), 0.0_dp)
      rule_str = 'Ogata'
      ay2 = [0.5_dp, 0.5_dp]; az2 = [6.0_dp, 8.0_dp]; am2 = [12.0_dp, 16.0_dp]
      call rad3(unit_no, cnt, 'SKYE_SOL', 'solid_mix_ogata', 'f', 0, &
         solid_mixing_rule_correction(rule_str, 2, ay2, az2, make_o3(15.0_dp, 1.0_dp, 0.0_dp)))
      rule_str = 'PC'
      ay2 = [0.5_dp, 0.5_dp]; az2 = [0.0_dp, 6.0_dp]
      call rad3(unit_no, cnt, 'SKYE_SOL', 'solid_mix_with_z0', 'f', 0, &
         solid_mixing_rule_correction(rule_str, 2, ay2, az2, make_o3(15.0_dp, 1.0_dp, 0.0_dp)))

      ! 3. skye_ideal & skye_thermodynamics
      ay2 = [0.5_dp, 0.5_dp]; acmi2 = [12.0_dp, 15.9949_dp]
      fion_ad = compute_F_ideal_ion(t_ad, d_ad, 14.0_dp, 2, acmi2, ay2)
      call rad3(unit_no, cnt, 'SKYE_IDEAL', 'f_ideal_ion', 'f', 0, fion_ad)
      xne_ad = compute_xne(d_ad, 1.0_dp / 14.0_dp, 7.0_dp)
      call rad3(unit_no, cnt, 'SKYE_IDEAL', 'compute_xne', 'xne', 0, xne_ad)

      ht => eos_ht
      ierr_loc = 0
      call compute_ideal_ele(t_ad% val, d_ad% val, 7.0_dp/14.0_dp * d_ad% val, log10(t_ad% val), log10(d_ad% val), &
         7.0_dp, 1.0_dp/14.0_dp, 7.0_dp/14.0_dp, ht, fele_ad, eta_ad, xne_ad, ierr_loc)
      call rad3(unit_no, cnt, 'SKYE_IDEAL', 'ideal_ele', 'f', ierr_loc, fele_ad)
      call rad3(unit_no, cnt, 'SKYE_IDEAL', 'ideal_ele', 'eta', ierr_loc, eta_ad)

      f_tot = fion_ad + fele_ad + compute_F_rad(t_ad, d_ad)
      call thermodynamics_from_free_energy(f_tot, t_ad, d_ad, s_ad, e_ad, p_ad)
      call rad3(unit_no, cnt, 'SKYE_THERM', 'from_f', 's', 0, s_ad)
      call rad3(unit_no, cnt, 'SKYE_THERM', 'from_f', 'e', 0, e_ad)
      call rad3(unit_no, cnt, 'SKYE_THERM', 'from_f', 'p', 0, p_ad)
      call compute_derived_quantities(t_ad, d_ad, s_ad, e_ad, p_ad, cv_ad, cp_ad, chit_ad, chid_ad, &
         gam1_ad, gam2_ad, gam3_ad, nabad_ad, cs_ad)
      call rad3(unit_no, cnt, 'SKYE_THERM', 'derived', 'gam1', 0, gam1_ad)
      call rad3(unit_no, cnt, 'SKYE_THERM', 'derived', 'cs', 0, cs_ad)

      ! 4. nonideal_corrections across solid (Ogata/PC), blur transition, liquid, and extrapolation
      ay2 = [0.5_dp, 0.5_dp]; az2 = [6.0_dp, 8.0_dp]; am2 = [12.0_dp, 16.0_dp]
      rule_str = 'Ogata'
      call nonideal_corrections(2, ay2, az2, am2, 150.0_dp, 200.0_dp, rule_str, &
         make_o3(1.0d7, 0.0_dp, 1.0_dp), make_o3(2.0d6, 1.0_dp, 0.0_dp), &
         make_o3(3.0d30, 0.0_dp, 0.5_dp*6.022d23), 14.0_dp, df_ad, ldt_ad, ldr_ad, phase_ad)
      call rad3(unit_no, cnt, 'SKYE_NONID', 'solid_ogata', 'df', 0, df_ad)
      call rad3(unit_no, cnt, 'SKYE_NONID', 'solid_ogata', 'phase', 0, phase_ad)

      ! 5. Get_Skye_EOS_Results & get_Skye_for_eosdt (PC vs Ogata, with/without ion offsets)
      call setup_co_sp(cid, niso)
      xa2 = [0.5_dp, 0.5_dp]
      call basic_composition_info(2, cid, xa2, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call Get_Skye_EOS_Results(rq, z_c, x_c, abar, zbar, 1.0d6, 6.0_dp, 5.0d6, log10(5.0d6), &
         2, cid, xa2, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_res26(unit_no, cnt, 'SKYE_HI', 'results_melt_pc', ierr_loc, res, dlnd, dlnt)

      rq% Skye_solid_mixing_rule = 'Ogata'
      rq% Skye_use_ion_offsets = .false.
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
      call get_Skye_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 2, cid, niso, xa2, &
         1.0d7, 7.0_dp, 2.0d6, log10(2.0d6), 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call emit_res26(unit_no, cnt, 'SKYE_HI', 'for_eosdt_sol_ogata_nooff', ierr_loc, res, dlnd, dlnt)
      rq% Skye_solid_mixing_rule = 'PC'
      rq% Skye_use_ion_offsets = .true.

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_skye_submodules_and_highlevel

   ! -------------------------------------------------------------------------
   ! Section 7: eosdt_eval / eosdt_load_tables / eosdt_support / 4D regimes
   ! -------------------------------------------------------------------------
   subroutine emit_eosdt_tables_and_blends(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, iQ, iT, k
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      type(DT_xz_Info), pointer :: xz_p
      type(EosDT_XZ_Info), pointer :: ep
      real(dp) :: xa7(7), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_26(nv, 7), dX(nv), dZ(nv)
      real(dp) :: fval(nv), dfdx(nv), dfdy(nv), logQ0, logQ1, logT0, logT1, logQ, lt_in
      real(dp) :: alfa, dat, dar
      logical :: skip
      character(len=256) :: fn, cn, tcn
      real(dp) :: free_pts(8, 3), opal_pts(9, 3)

      call setup_7sp(cid, niso)
      xa7 = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      call basic_composition_info(7, cid, xa7, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      ! Trigger table loading cleanly
      call eosDT_get_component(eh, i_eos_OPAL_SCVH, 7, cid, niso, xa7, &
         1.0d-2, -2.0_dp, 1.0d5, 5.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call eosDT_get_component(eh, i_eos_FreeEOS, 7, cid, niso, xa7, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)

      ! 1. Test_one_eosDT_component + get_level0_for_eosdt + get_other_for_eosdt
      do k = 1, 5
         res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_26 = 0.0_dp
         call Test_one_eosDT_component(rq, k, z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
            1.0d-2, arg_not_provided, 1.0d6, arg_not_provided, res, dlnd, dlnt, ddxa_26, ierr_loc)
         call r3(unit_no, cnt, 'EOSDT_COMP', 'test_comp_'//achar(48+k), 'ch1_pgas', ierr_loc, &
            res(i_lnPgas), dlnd(i_lnPgas), dlnt(i_lnPgas))
      end do
      call Test_one_eosDT_component(rq, i_eos_ideal, z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d-13, -13.0_dp, 1.0d4, 4.0_dp, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call r3(unit_no, cnt, 'EOSDT_COMP', 'test_comp_7', 'ch1_pgas', ierr_loc, res(i_lnPgas), dlnd(i_lnPgas), dlnt(i_lnPgas))

      call get_level0_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call r3(unit_no, cnt, 'EOSDT_COMP', 'level0_null', 'skip', ierr_loc, merge(1.0_dp, 0.0_dp, skip), 0.0_dp, 0.0_dp)

      ierr_loc = 77
      call get_other_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa7, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      call r3(unit_no, cnt, 'EOSDT_COMP', 'other_null', 'skip', ierr_loc, merge(1.0_dp, 0.0_dp, skip), 0.0_dp, 0.0_dp)

      ! 2. Get_eosDT_Table_Filenames (full filename output with _CO suffix too!)
      xz_p => FreeEOS_XZ_struct
      call Get_eosDT_Table_Filenames(rq, eosdt_max_FreeEOS, xz_p, 1, 13, 'MESA', fn, cn, tcn)
      call s1(unit_no, cnt, 'DT_LOAD', 'filenames_free_iz13', 'fname', 0, fn)
      xz_p => eosDT_XZ_struct
      call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_p, 2, 1, 'MESA', fn, cn, tcn)
      call s1(unit_no, cnt, 'DT_LOAD', 'filenames_opal_ix2_iz1', 'fname', 0, fn)

      ! 3. Direct Get1_eosdt_XTable_Results, Get1_eosdt_for_X (cubic & linear), Get1_eosdt_Results, Do_EoS_Interpolations
      xa7 = [0.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      call eosDT_get_component(eh, i_eos_FreeEOS, 7, cid, niso, xa7, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      ep => FreeEOS_XZ_data(1, 1)
      logQ = -2.0_dp - 2.0_dp * 6.0_dp + 12.0_dp
      call Locate_logQ(rq, ep, logQ, iQ, logQ0, logQ1, ierr_loc)
      lt_in = 6.0_dp
      call Locate_logT(rq, ep, lt_in, iT, logT0, logT1, ierr_loc)
      call r3(unit_no, cnt, 'DT_INTERP', 'locate_q_t', 'iq_q0_q1', ierr_loc, real(iQ, dp), logQ0, logQ1)
      call r3(unit_no, cnt, 'DT_INTERP', 'locate_q_t', 'it_t0_t1', ierr_loc, real(iT, dp), logT0, logT1)
      call Do_EoS_Interpolations(1, nv, nv, ep% num_logQs, ep% logQs, ep% num_logTs, ep% logTs, &
         ep% tbl1, iQ, iT, logQ0, logQ, logQ1, logT0, lt_in, logT1, fval, dfdx, dfdy, ierr_loc)
      call r3(unit_no, cnt, 'DT_INTERP', 'do_eos_interp', 'ch1_3', ierr_loc, fval(1), fval(2), fval(3))
      call r3(unit_no, cnt, 'DT_INTERP', 'do_eos_interp', 'dfdx_dy_1', ierr_loc, dfdx(1), dfdy(1), fval(12))

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp
      call Get1_eosdt_XTable_Results(rq, eosdt_max_FreeEOS, 1, 1, 1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, &
         res, dlnd, dlnt, ierr_loc)
      call emit_res26(unit_no, cnt, 'DT_INTERP', 'xtable_free_1_1', ierr_loc, res, dlnd, dlnt)

      xz_p => FreeEOS_XZ_struct
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; dX = 0.0_dp
      call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_p, 1, 0.35_dp, 1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, &
         res, dlnd, dlnt, dX, ierr_loc)
      call r3(unit_no, cnt, 'DT_INTERP', 'for_x_cubic', 'ch1_dX', ierr_loc, res(1), dlnd(1), dX(1))

      rq% eosDT_use_linear_interp_for_X = .true.
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; dX = 0.0_dp
      call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_p, 1, 0.35_dp, 1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, &
         res, dlnd, dlnt, dX, ierr_loc)
      call r3(unit_no, cnt, 'DT_INTERP', 'for_x_linear', 'ch1_dX', ierr_loc, res(1), dlnd(1), dX(1))
      rq% eosDT_use_linear_interp_for_X = .false.

      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; dX = 0.0_dp; dZ = 0.0_dp
      call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_p, 0.03_dp, 0.65_dp, 1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, &
         res, dlnd, dlnt, dX, dZ, ierr_loc)
      call r3(unit_no, cnt, 'DT_INTERP', 'get1_z_interp', 'ch1_dX_dZ', ierr_loc, res(1), dX(1), dZ(1))

      ! 4. Get_FreeEOS_alfa (all cuts) & get_opal_scvh_alfa_and_partials (all 7 regions)
      free_pts(1,:) = [0.0_dp, 6.0_dp, 0.02_dp]
      free_pts(2,:) = [0.0_dp, 7.6_dp, 0.02_dp]
      free_pts(3,:) = [0.0_dp, 8.2_dp, 0.02_dp]
      free_pts(4,:) = [-15.0_dp, 5.0_dp, 0.02_dp]
      free_pts(5,:) = [4.0_dp, 6.0_dp, 0.02_dp]
      free_pts(6,:) = [0.0_dp, 6.0_dp, 0.50_dp]
      free_pts(7,:) = [0.0_dp, 2.5_dp, 0.02_dp]
      free_pts(8,:) = [0.0_dp, 6.0_dp, 1.00_dp]
      do k = 1, 8
         call Get_FreeEOS_alfa(rq, .false., free_pts(k,1), free_pts(k,2), free_pts(k,3), &
            abar, zbar, alfa, dat, dar, ierr_loc)
         call r3(unit_no, cnt, 'DT_ALFA', 'free_'//achar(48+k), 'alfa', ierr_loc, alfa, dat, dar)
      end do

      opal_pts(1,:) = [-2.0_dp, 5.0_dp, 0.02_dp]
      opal_pts(2,:) = [4.5_dp,  7.6_dp, 0.02_dp]
      opal_pts(3,:) = [-8.0_dp, 4.0_dp, 0.02_dp]
      opal_pts(4,:) = [2.0_dp,  4.0_dp, 0.02_dp]
      opal_pts(5,:) = [-12.0_dp, 6.0_dp, 0.02_dp]
      opal_pts(6,:) = [6.0_dp,  8.5_dp, 0.02_dp]
      opal_pts(7,:) = [-2.0_dp, 5.0_dp, 0.08_dp]
      opal_pts(8,:) = [-2.0_dp, 5.0_dp, 0.50_dp]
      opal_pts(9,:) = [-2.0_dp, 2.2_dp, 0.02_dp]
      do k = 1, 9
         call get_opal_scvh_alfa_and_partials(rq, opal_pts(k,2), opal_pts(k,1), opal_pts(k,3), &
            alfa, dar, dat, ierr_loc)
         call r3(unit_no, cnt, 'DT_ALFA', 'opal_'//achar(48+k), 'alfa', ierr_loc, alfa, dar, dat)
      end do

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_eosdt_tables_and_blends

   ! -------------------------------------------------------------------------
   ! Section 8: eospt_eval + inverse (eosDT_get_T / eosDT_get_Rho / do_safe_get_Rho_T / eosPT_get*)
   ! -------------------------------------------------------------------------
   subroutine emit_eospt_and_inverse(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, calls, k
      integer, pointer :: cid(:), niso(:)
      real(dp) :: xa7(7), x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx
      real(dp) :: res(nv), dlnd(nv), dlnt(nv), ddxa_2(2, 7), ddxa_26(nv, 7)
      real(dp) :: rho, lrho, t, lt, lpg, d1, d2, target_e, target_s, target_r, target_pgas, target_egas, target_logptot
      real(dp) :: lr_g, lr_lo, lr_hi, lt_g, lt_lo, lt_hi, pg_g, pg_lo, pg_hi

      call setup_7sp(cid, niso)
      xa7 = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      call basic_composition_info(7, cid, xa7, x_c, y_c, z_c, abar, zbar, z2b, z53b, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)

      ! Seed forward state for inverse verification
      rho = 1.0d-2; lrho = -2.0_dp; t = 1.0d6; lt = 6.0_dp
      call eosDT_get(eh, 7, cid, niso, xa7, rho, lrho, t, lt, res, dlnd, dlnt, ddxa_2, ierr_loc)
      lpg = res(i_lnPgas) / ln10
      target_pgas = res(i_lnPgas)
      target_e = res(i_lnE)
      target_s = res(i_lnS)
      target_r = lrho
      target_egas = exp(target_e) - crad * t * t * t * t / rho
      target_logptot = log10(exp(target_pgas) + crad * t * t * t * t / 3.0_dp)

      ! 1. eosDT_get_T & eosDT_get_Rho (auto bounds, explicit args, Brent path, i_egas & i_logPtot)
      lt_g = 5.8_dp
      call eosDT_get_T(eh, 7, cid, niso, xa7, lrho, i_lnE, target_e, 1.0d-10, 1.0d-10, 40, &
         lt_g, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         t, res, dlnd, dlnt, ddxa_2, calls, ierr_loc)
      call r3(unit_no, cnt, 'INVERSE', 'dt_get_t_auto', 'lt_calls_pgas', ierr_loc, t, real(calls, dp), res(i_lnPgas))

      lr_g = -2.2_dp
      call eosDT_get_Rho(eh, 7, cid, niso, xa7, lt, i_lnPgas, target_pgas, 1.0d-10, 1.0d-10, 40, &
         lr_g, -4.0_dp, 0.0_dp, arg_not_provided, arg_not_provided, &
         lrho, res, dlnd, dlnt, ddxa_2, calls, ierr_loc)
      call r3(unit_no, cnt, 'INVERSE', 'dt_get_rho_bnds', 'lr_calls_e', ierr_loc, lrho, real(calls, dp), res(i_lnE))

      call eosDT_get_Rho(eh, 7, cid, niso, xa7, lt, i_egas, target_egas, 1.0d-10, 1.0d-10, 40, &
         -1.4_dp, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         lrho, res, dlnd, dlnt, ddxa_2, calls, ierr_loc)
      call r3(unit_no, cnt, 'INVERSE', 'dt_get_rho_egas', 'lr_calls_e', ierr_loc, lrho, real(calls, dp), res(i_lnE))

      call eosDT_get_T(eh, 7, cid, niso, xa7, target_r, i_logPtot, target_logptot, 1.0d-10, 1.0d-10, 40, &
         4.5_dp, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         t, res, dlnd, dlnt, ddxa_2, calls, ierr_loc)
      call r3(unit_no, cnt, 'INVERSE', 'dt_get_t_logptot', 'lt_calls_pgas', ierr_loc, t, real(calls, dp), res(i_lnPgas))

      ! 2. Get_PT_Results_using_DT + eosPT_get + eosPT_get_T + eospt_eval::get_T / get_Pgas
      res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_2 = 0.0_dp
      call eosPT_get(eh, 7, cid, niso, xa7, exp10(lpg), lpg, 1.0d6, 6.0_dp, &
         rho, lrho, d1, d2, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'EOSPT', 'pt_get_nom', ierr_loc, res, dlnd, dlnt)
      call r3(unit_no, cnt, 'EOSPT', 'pt_get_nom', 'rho_partials', ierr_loc, lrho, d1, d2)

      call eosPT_get_T(eh, 7, cid, niso, xa7, lpg, i_lnS, target_s, 1.0d-10, 1.0d-10, 40, &
         5.8_dp, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         t, rho, lrho, d1, d2, res, dlnd, dlnt, ddxa_2, calls, ierr_loc)
      call r3(unit_no, cnt, 'EOSPT', 'pt_get_t_auto', 'lt_lr_calls', ierr_loc, t, lrho, real(calls, dp))
      call r3(unit_no, cnt, 'EOSPT', 'pt_get_t_auto', 'partials_e', ierr_loc, d1, d2, res(i_lnE))

      call pt_get_T(eh, z_c, x_c, abar, zbar, 7, cid, niso, xa7, lpg, i_lnE, target_e, &
         1.0d-10, 1.0d-10, 40, 5.7_dp, 4.5_dp, 7.5_dp, arg_not_provided, arg_not_provided, &
         t, rho, lrho, d1, d2, res, dlnd, dlnt, ddxa_26, calls, ierr_loc)
      call r3(unit_no, cnt, 'EOSPT', 'eval_get_t_bnds', 'lt_lr_calls', ierr_loc, t, lrho, real(calls, dp))

      call pt_get_Pgas(eh, z_c, x_c, abar, zbar, 7, cid, niso, xa7, 6.0_dp, i_lnS, target_s, &
         1.0d-10, 1.0d-10, 40, lpg - 0.3_dp, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, &
         pg_g, rho, lrho, d1, d2, res, dlnd, dlnt, ddxa_26, calls, ierr_loc)
      call r3(unit_no, cnt, 'EOSPT', 'eval_get_pgas_auto', 'lpg_lr_calls', ierr_loc, pg_g, lrho, real(calls, dp))

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_eospt_and_inverse

   ! -------------------------------------------------------------------------
   ! Section 9: other_eos stubs + eos_lib controls / counters
   ! -------------------------------------------------------------------------
   subroutine emit_other_and_controls(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, n_dt, n_fe, k
      integer, pointer :: cid(:), niso(:)
      real(dp) :: xa7(7), res(nv), dlnd(nv), dlnt(nv), ddxa_2(2, 7)
      real(dp) :: frac, dfdr, dfdt
      character(len=256) :: cval

      call setup_7sp(cid, niso)
      xa7 = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      eh = alloc_eos_handle(ierr_loc)

      frac = 0.5_dp; dfdr = 1.0_dp; dfdt = -1.0_dp; ierr_loc = 77
      call null_other_eos_frac(eh, 7, cid, niso, xa7, 1.0_dp, 0.0_dp, 1.0d6, 6.0_dp, frac, dfdr, dfdt, ierr_loc)
      call r3(unit_no, cnt, 'OTHER_CTRL', 'null_frac', 'frac', ierr_loc, frac, dfdr, dfdt)

      res = 3.0_dp; dlnd = 4.0_dp; dlnt = 5.0_dp; ddxa_2 = 6.0_dp; ierr_loc = 77
      call null_other_eos_component(eh, 7, cid, niso, xa7, 1.0_dp, 0.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'OTHER_CTRL', 'null_comp', ierr_loc, res, dlnd, dlnt)
      do k = 1, 7
         call r3(unit_no, cnt, 'OTHER_CTRL', 'null_comp', 'dxa_s'//achar(48+k), ierr_loc, &
            ddxa_2(1, k), ddxa_2(2, k), 0.0_dp)
      end do

      res = 3.0_dp; dlnd = 4.0_dp; dlnt = 5.0_dp; ddxa_2 = 6.0_dp; ierr_loc = 77
      call null_other_eos_results(eh, 7, cid, niso, xa7, 1.0_dp, 0.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_2, ierr_loc)
      call emit_res26(unit_no, cnt, 'OTHER_CTRL', 'null_results', ierr_loc, res, dlnd, dlnt)
      do k = 1, 7
         call r3(unit_no, cnt, 'OTHER_CTRL', 'null_results', 'dxa_s'//achar(48+k), ierr_loc, &
            ddxa_2(1, k), ddxa_2(2, k), 0.0_dp)
      end do

      call num_eos_files_loaded(n_dt, n_fe)
      call r3(unit_no, cnt, 'OTHER_CTRL', 'files_loaded', 'counts', 0, real(n_dt, dp), real(n_fe, dp), 0.0_dp)

      call r3(unit_no, cnt, 'OTHER_CTRL', 'def_init_zs', 'dt_zs', 0, &
         eosDT_XZ_struct% Zs(1), eosDT_XZ_struct% Zs(2), eosDT_XZ_struct% Zs(3))
      call r3(unit_no, cnt, 'OTHER_CTRL', 'def_init_nx', 'free_nxs', 0, &
         real(FreeEOS_XZ_struct% nXs_for_Z(1), dp), real(FreeEOS_XZ_struct% nXs_for_Z(13), dp), &
         FreeEOS_XZ_struct% Zs(15))

      call eos_set_control_namelist(eh, 'use_CMS', '.true.', ierr_loc)
      cval = ''
      call eos_get_control_namelist(eh, 'use_CMS', cval, ierr_loc)
      call s1(unit_no, cnt, 'OTHER_CTRL', 'ctrl_roundtrip', 'use_CMS', ierr_loc, cval)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_other_and_controls

end program gen_eos_parity_1505_oracles
