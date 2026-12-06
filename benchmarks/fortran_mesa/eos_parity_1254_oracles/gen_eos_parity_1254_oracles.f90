! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_eos_parity_1254_oracles
!
! Generates `mesa_26_4_1_eos_parity_1254_oracles.tsv` directly from compiled
! upstream MESA 26.4.1 (`libeos.a`, `libmath.a` / `CRMATH`, `libauto_diff.a`)
! for Wave-2 EOS parity card #1254:
!   - `PREZ`: `pre_z(1..=1000)` verification against Rust `spyres_math::pow`
!   - `CORMIX`: #886 AD-to-AD `pow(GAMImean, P3)` / `pow(1+GQ, R)`
!   - `ALPHA` / `AXIS` / `HELM` / `SKYE` / `XTABLE`: #1160 `maxsd`/`minsd`/`cvttsd2si`
!   - `NEG`: unary negation order `-((A*B)/C)` vs `-A*B/C` (`-0.0` bits)
!   - `PC1162` / `GAMMA_DE`: #1162 `inout` mutations and error guards
!   - `EOSLIB`: `Radiation_*`, `eos_gamma_*`, `eos_get_helm_results`,
!     `eosDT_get_component`, `get_PT_args`, `get_ideal_alfa`
!   - Uninitialised-read rows (NOT reference values, rejected by SPYRES under
!     DECISIONS #43): `ALFA/{skye_lr_nan,skye_lt_nan}/skye_simple` (#1272,
!     skye.f90:148-166) and `IDEAL_ALFA/*` (#1273, ideal.f90:34-48).
!
! CLI modes:
!   gen_eos_parity_1254_oracles <out_tsv>
!   gen_eos_parity_1254_oracles --dump-all-prez <out_tsv>
! -----------------------------------------------------------------------------
program gen_eos_parity_1254_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
   use auto_diff
   use const_def, only: dp, arg_not_provided, crad, ln10
   use const_lib, only: const_init
   use math_def, only: pre_z, max_precomp_ints
   use math_lib, only: MATH_BACKEND, math_init, exp, exp10, log, log10
   use chem_def, only: num_chem_isos
   use chem_lib, only: chem_init, chem_shutdown, chem_get_iso_id, basic_composition_info
   use eos_def
   use eos_lib
   use pc_eos, only: CORMIX, FERMI10, ELECT11, ELECT11b, SOMMERF, FERINV7, &
      CHEMFIT, BLIN9, BLIN9b, HLfit12, FHARM12, FITION9, FSCRliq8, FSCRsol8, EXCOR7
   use pc_support, only: get_EXCOR7
   use skye, only: Get_Skye_alfa, Get_Skye_alfa_simple, Get_Skye_EOS_Results
   use skye_ideal, only: compute_F_rad
   use skye_coulomb, only: nonideal_corrections
   use skye_coulomb_liquid, only: ocp_liquid_screening_free_energy_correction
   use skye_coulomb_solid, only: ocp_solid_screening_free_energy_correction, solid_mixing_rule_correction
   use skye_thermodynamics, only: pack_for_export
   use helm, only: helmeos2
   use eos_helm_eval, only: Get_HELM_Results
   use eosdt_eval, only: Test_one_eosDT_component, Locate_logQ, Locate_logT, &
      Get_FreeEOS_alfa, get_HELM_alfa, get1_for_eosdt, Get1_eosdt_Results, Get1_eosdt_for_X
   use eospc_eval, only: Get_PC_alfa
   use eoscms_eval, only: eosCMS_X_Info, eosCMS_X_data, Get_CMS_alfa, get_CMS_for_eosdt, &
      cms_locate_logT => locate_logT, cms_locate_logRho => locate_logRho
   use eospt_eval, only: get_PT_args
   use ideal, only: get_ideal_alfa
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str, arg1, arg2
   integer :: ierr, u, rc, nargs

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'

   nargs = command_argument_count()
   arg1 = ''
   arg2 = ''
   if (nargs >= 1) call get_command_argument(1, arg1)
   if (nargs >= 2) call get_command_argument(2, arg2)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(' ', .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'

   if (trim(arg1) == '--dump-all-prez') then
      out_path = arg2
      if (len_trim(out_path) == 0) stop 'missing output path for --dump-all-prez'
      open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
      if (ierr /= 0) stop 'failed to open prez output'
      call emit_all_prez(u)
      close(u)
      call eos_shutdown()
      call chem_shutdown()
      stop 0
   end if

   out_path = arg1
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_eos_parity_1254_oracles.tsv'

   mesa_ver = 'unknown'
   open(newunit=u, file=trim(mesa_dir)//'/data/version_number', status='old', action='read', iostat=ierr)
   if (ierr == 0) then
      read(u, '(A)', iostat=ierr) mesa_ver
      close(u)
   end if

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   rc = 0
   write(u, '(A)') '# SPYRES upstream Fortran MESA 26.4.1 EOS #1254 Wave-2 parity hex oracles'
   write(u, '(A)') '# mesa_version_number=' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag=26.4.1'
   write(u, '(A)') '# mesa_git_commit=c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version=' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend=' // trim(MATH_BACKEND)
   write(u, '(A)') '# compiler=' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags=' // trim(adjustl(fflags_str))
   write(u, '(A)') '# schema: REC<TAB>section<TAB>case_id<TAB>field<TAB>ierr<TAB>hex0<TAB>hex1<TAB>hex2'
   write(u, '(A)') '# schema_prez: PREZ<TAB>iz<TAB>z5_3<TAB>z7_6<TAB>z0p475<TAB>sqlogz<TAB>logz<TAB>zp1_3_2<TAB>z3_2<TAB>z7_3<TAB>zm1_3<TAB>zm1_2<TAB>z2<TAB>zm1_4<TAB>logz_3_2<TAB>zm0p267<TAB>z5<TAB>z6<TAB>z2_3<TAB>zm3_2'
   write(u, '(A)') '# uninitialised_read_rows: REC ALFA {skye_lr_nan,skye_lt_nan} skye_simple (#1272) & IDEAL_ALFA/* (#1273) rejected under #43, NOT reference values'

   call emit_prez_sample(u, rc)
   call emit_cormix_cases(u, rc)
   call emit_alfa_and_minmax_cases(u, rc)
   call emit_axis_locate_and_xtable_cases(u, rc)
   call emit_helm_edge_cases(u, rc)
   call emit_skye_neg_and_edge_cases(u, rc)
   call emit_pc_neg_and_1162_cases(u, rc)
   call emit_eoslib_helpers(u, rc)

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

   subroutine write_prez_line(unit_no, iz)
      integer, intent(in) :: unit_no, iz
      write(unit_no, '(A,A1,I0,18(A1,A16))') 'PREZ', char(9), iz, &
         char(9), hex64(pre_z(iz)% z5_3), char(9), hex64(pre_z(iz)% z7_6), &
         char(9), hex64(pre_z(iz)% z0p475), char(9), hex64(pre_z(iz)% sqlogz), &
         char(9), hex64(pre_z(iz)% logz), char(9), hex64(pre_z(iz)% zp1_3_2), &
         char(9), hex64(pre_z(iz)% z3_2), char(9), hex64(pre_z(iz)% z7_3), &
         char(9), hex64(pre_z(iz)% zm1_3), char(9), hex64(pre_z(iz)% zm1_2), &
         char(9), hex64(pre_z(iz)% z2), char(9), hex64(pre_z(iz)% zm1_4), &
         char(9), hex64(pre_z(iz)% logz_3_2), char(9), hex64(pre_z(iz)% zm0p267), &
         char(9), hex64(pre_z(iz)% z5), char(9), hex64(pre_z(iz)% z6), &
         char(9), hex64(pre_z(iz)% z2_3), char(9), hex64(pre_z(iz)% zm3_2)
   end subroutine write_prez_line

   subroutine emit_all_prez(unit_no)
      integer, intent(in) :: unit_no
      integer :: iz
      do iz = 1, max_precomp_ints
         call write_prez_line(unit_no, iz)
      end do
   end subroutine emit_all_prez

   subroutine emit_prez_sample(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer, parameter :: zs(42) = [ &
         1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, &
         17, 18, 19, 20, 22, 24, 26, 28, 30, 32, 36, 40, 50, 54, &
         56, 79, 82, 92, 100, 118, 137, 250, 500, 750, 999, 1000 ]
      integer :: k
      do k = 1, size(zs)
         call write_prez_line(unit_no, zs(k))
         cnt = cnt + 1
      end do
   end subroutine emit_prez_sample

   subroutine emit_cormix_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: nan_v, pinf_v, neg0_v
      type(auto_diff_real_2var_order1) :: rs, game, f, u, p, s, cv, pdt, pdr

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      neg0_v = -0.0_dp

      ! 1. C/O 50-50 by number (Z=6, 8) using crmath pow matching MESA pre_z / math_lib
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp)
      game = make_o1(12.0_dp, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 7.0_dp, 50.0_dp, 0.5_dp*(pow(6.0_dp, 2.5_dp) + pow(8.0_dp, 2.5_dp)), &
         0.5_dp*(pow(6.0_dp, 5.0_dp/3.0_dp) + pow(8.0_dp, 5.0_dp/3.0_dp)), &
         0.5_dp*(6.0_dp*pow(7.0_dp, 1.5_dp) + 8.0_dp*pow(9.0_dp, 1.5_dp)), f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_co_eip', f, u, p, s, cv, pdt, pdr)

      ! 2. H/He OCP branch (rs < 1e-9)
      rs = make_o1(1.0d-12, 1.0_dp, 0.0_dp)
      game = make_o1(0.5_dp, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 1.5_dp, 2.5_dp, 0.5_dp*(1.0_dp + pow(2.0_dp, 2.5_dp)), &
         0.5_dp*(1.0_dp + pow(2.0_dp, 5.0_dp/3.0_dp)), 0.0_dp, f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_hhe_ocp', f, u, p, s, cv, pdt, pdr)

      ! 3. Pure C12 (D == 1 -> zero)
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp)
      game = make_o1(10.0_dp, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 6.0_dp, 36.0_dp, pow(6.0_dp, 2.5_dp), pow(6.0_dp, 5.0_dp/3.0_dp), &
         6.0_dp*pow(7.0_dp, 1.5_dp), f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_pure_c12', f, u, p, s, cv, pdt, pdr)

      ! 4. Tiny GAME = 1d-12 (AD-to-AD pow(GAMImean, P3) finite derivative test;
      ! note var2(0.0) produces 0*Inf=-NaN where LLVM -O3 sinks inline fneg sign)
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp)
      game = make_o1(1.0d-12, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 7.0_dp, 50.0_dp, 134.8199_dp, 25.9073_dp, 163.65_dp, &
         f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_game_tiny', f, u, p, s, cv, pdt, pdr)

      ! 5. RS = -0.0, GAME = 2.0 (OCP -0.0 + AD-to-AD pow(GAMImean, P3) parity)
      rs = make_o1(neg0_v, 0.0_dp, 0.0_dp)
      game = make_o1(2.0_dp, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 7.0_dp, 50.0_dp, 134.8199_dp, 25.9073_dp, 163.65_dp, &
         f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_rs_neg0', f, u, p, s, cv, pdt, pdr)
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp)

      ! 6. Large finite GAME = 500.0 (AD-to-AD pow & R/GQ regime parity with physical positive Z321bar)
      game = make_o1(500.0_dp, 0.0_dp, 1.0_dp)
      call CORMIX(rs, game, 7.0_dp, 50.0_dp, 134.8199_dp, 25.9073_dp, 163.65_dp, &
         f, u, p, cv, pdt, pdr)
      s = u - f
      call emit_cormix_out(unit_no, cnt, 'cormix_game_large', f, u, p, s, cv, pdt, pdr)
   end subroutine emit_cormix_cases

   subroutine emit_cormix_out(unit_no, cnt, cid_str, f, u, p, s, cv, pdt, pdr)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_str
      type(auto_diff_real_2var_order1), intent(in) :: f, u, p, s, cv, pdt, pdr
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'f', 0, f)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'u', 0, u)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'p', 0, p)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 's', 0, s)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'cv', 0, cv)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'pdt', 0, pdt)
      call rad1(unit_no, cnt, 'CORMIX', cid_str, 'pdr', 0, pdr)
   end subroutine emit_cormix_out

   subroutine emit_alfa_and_minmax_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc
      type(EoS_General_Info), pointer :: rq
      real(dp) :: nan_v, pinf_v, ninf_v, alfa, dat, dar
      real(dp) :: xs(4), xval, raw_c

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      if (ierr_loc /= 0) stop 'eos_ptr failed'

      ! Get_Skye_alfa / Get_Skye_alfa_simple (skye.o:0x1340,0x1389,0x13c8,0x1405,0x15d4,0x15f7)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_nominal', 2.0_dp, 7.0_dp, 0.0_dp, 12.0_dp, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_blend', 3.0_dp, 6.5_dp, 0.0_dp, 12.0_dp, 6.0_dp)
      ! Uninitialised-read rows (#1272, skye.f90:148-166): skye_simple output is NOT a reference value (rejected by SPYRES under #43).
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_lr_nan', nan_v, 7.0_dp, 0.0_dp, 12.0_dp, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_lt_nan', 2.0_dp, nan_v, 0.0_dp, 12.0_dp, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_lr_far_hi', 100.0_dp, 7.0_dp, 0.0_dp, 12.0_dp, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_lr_far_lo', -100.0_dp, 7.0_dp, 0.0_dp, 12.0_dp, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_abar_nan', 2.0_dp, 7.0_dp, 0.0_dp, nan_v, 6.0_dp)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_zbar_nan', 2.0_dp, 7.0_dp, 0.0_dp, 12.0_dp, nan_v)
      call probe_skye_alfa(unit_no, cnt, rq, 'skye_abar_tiny', 2.0_dp, 7.0_dp, 0.0_dp, 1.0d-12, 6.0_dp)

      ! get_HELM_alfa (eosdt_eval.o:0x7b12, 0x7b35)
      call probe_helm_alfa(unit_no, cnt, rq, 'helm_nominal', 1.0_dp, 6.0_dp)
      call probe_helm_alfa(unit_no, cnt, rq, 'helm_lr_nan', nan_v, 6.0_dp)
      call probe_helm_alfa(unit_no, cnt, rq, 'helm_lt_nan', 1.0_dp, nan_v)
      call probe_helm_alfa(unit_no, cnt, rq, 'helm_lr_far_hi', 100.0_dp, 6.0_dp)
      call probe_helm_alfa(unit_no, cnt, rq, 'helm_lr_far_lo', -100.0_dp, 6.0_dp)

      ! Get_FreeEOS_alfa / Get_PC_alfa / Get_CMS_alfa with NaN/Inf
      ierr_loc = 0
      call Get_FreeEOS_alfa(rq, .false., nan_v, 6.0_dp, 0.02_dp, 1.3_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', 'freeeos_lr_nan', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call Get_FreeEOS_alfa(rq, .false., 1.0_dp, nan_v, 0.02_dp, 1.3_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', 'freeeos_lt_nan', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call Get_PC_alfa(rq, nan_v, 6.0_dp, 0.02_dp, 12.0_dp, 6.0_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', 'pc_lr_nan', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call Get_CMS_alfa(rq, nan_v, 6.0_dp, 0.02_dp, 1.3_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', 'cms_lr_nan', 'alfa', ierr_loc, alfa, dat, dar)

      call free_eos_handle(eh)
   end subroutine emit_alfa_and_minmax_cases

   subroutine probe_skye_alfa(unit_no, cnt, rq, cid_str, lr, lt, z_v, ab, zb)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      type(EoS_General_Info), pointer :: rq
      character(len=*), intent(in) :: cid_str
      real(dp), intent(in) :: lr, lt, z_v, ab, zb
      real(dp) :: alfa, dat, dar
      integer :: ierr_loc
      ierr_loc = 0
      call Get_Skye_alfa(rq, lr, lt, z_v, ab, zb, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', cid_str, 'skye', ierr_loc, alfa, dat, dar)
      ierr_loc = 0
      call Get_Skye_alfa_simple(rq, lr, lt, z_v, ab, zb, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', cid_str, 'skye_simple', ierr_loc, alfa, dat, dar)
   end subroutine probe_skye_alfa

   subroutine probe_helm_alfa(unit_no, cnt, rq, cid_str, lr, lt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      type(EoS_General_Info), pointer :: rq
      character(len=*), intent(in) :: cid_str
      real(dp), intent(in) :: lr, lt
      real(dp) :: alfa, dat, dar
      integer :: ierr_loc
      ierr_loc = 0
      call get_HELM_alfa(rq, lr, lt, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'ALFA', cid_str, 'helm', ierr_loc, alfa, dat, dar)
   end subroutine probe_helm_alfa

   subroutine emit_axis_locate_and_xtable_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, iQ, iT, iRho
      type(EoS_General_Info), pointer :: rq
      type(EosDT_XZ_Info), pointer :: ep
      type(eosCMS_X_Info), pointer :: c_cms
      type(DT_xz_Info), pointer :: xz_p
      real(dp) :: nan_v, pinf_v, ninf_v, neg0_v
      real(dp) :: logQ0, logQ1, logT0, logT1, logRho0, logRho1, x_in
      real(dp) :: xa(7), res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: ddxa_26(num_eos_basic_results, 7), d_dx(num_eos_basic_results), d_dz(num_eos_basic_results)
      real(dp) :: fxc, df_r, df_g, uxc, du_r, du_g, pxc, dp_r, dp_g, cvxc, dcv_r, dcv_g
      real(dp) :: sxc, ds_r, ds_g, pdtxc, dpdt_r, dpdt_g, pdrxc, dpdr_r, dpdr_g
      integer, pointer :: cid(:), niso(:)
      logical :: skip

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)
      neg0_v = -0.0_dp

      call setup_7sp(cid, niso)
      xa = 0.0_dp; xa(2) = 1.0_dp
      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      call eosDT_get_component(eh, i_eos_FreeEOS, 7, cid, niso, xa, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      rq% use_CMS = .true.
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, 0.0_dp, 4.0_dp, 2.0_dp, 7, cid, niso, xa, &
         10.0_dp, 1.0_dp, 3.33d7, log10(3.33d7), 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)

      ep => FreeEOS_XZ_data(1, 1)
      c_cms => eosCMS_X_data(1)

      ! 1. Locate_logQ / Locate_logT (iQ=1, logQ0, logQ1 clamped, ierr=-1 on NaN/+-Inf)
      x_in = nan_v; ierr_loc = 0
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'locate_logq_nan', 'iq_q0_q1', ierr_loc, real(iQ, dp), logQ0, logQ1)
      x_in = pinf_v; ierr_loc = 0
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'locate_logq_pinf', 'iq_q0_q1', ierr_loc, real(iQ, dp), logQ0, logQ1)
      x_in = ninf_v; ierr_loc = 0
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'locate_logq_ninf', 'iq_q0_q1', ierr_loc, real(iQ, dp), logQ0, logQ1)
      x_in = nan_v; ierr_loc = 0
      call Locate_logT(rq, ep, x_in, iT, logT0, logT1, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'locate_logt_nan', 'it_t0_t1', ierr_loc, real(iT, dp), logT0, logT1)

      ! 3. CMS locate_logRho / locate_logT with NaN / +Inf / -Inf
      x_in = nan_v
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call r3(unit_no, cnt, 'AXIS', 'cms_logrho_nan', 'ir_r0_r1', 0, real(iRho, dp), logRho0, logRho1)
      x_in = pinf_v
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call r3(unit_no, cnt, 'AXIS', 'cms_logrho_pinf', 'ir_r0_r1', 0, real(iRho, dp), logRho0, logRho1)
      x_in = nan_v
      call cms_locate_logT(c_cms, x_in, iT, logT0, logT1)
      call r3(unit_no, cnt, 'AXIS', 'cms_logt_nan', 'it_t0_t1', 0, real(iT, dp), logT0, logT1)

      ! 4. get_EXCOR7 with NaN/Inf (probes pc_support.o:0x5023..0x50e2 + 0x11cb!)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_nominal', 0.1_dp, 1.0_dp)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_rs_nan', nan_v, 1.0_dp)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_game_nan', 0.1_dp, nan_v)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_both_nan', nan_v, nan_v)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_rs_pinf', pinf_v, 1.0_dp)
      call probe_get_excor7(unit_no, cnt, 'excor7_tbl_rs_neg0', neg0_v, 1.0_dp)

      ! 5. Get1_eosdt_Results (Z <= max(zs[0], 1e-20) at eosdt_eval.o:0x2b69) + Get1_eosdt_for_X NaN X (0x2294,0x2298)
      xz_p => FreeEOS_XZ_struct
      call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_p, -0.0_dp, 0.7_dp, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, d_dz, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'get1_eosdt_z_neg0', 'ch1', ierr_loc, res(1), dlnd(1), dlnt(1))
      ! Uninitialized upstream branch: Get1_eosDT_Results(Z=NaN) leaves res_zx unset (`eosdt_eval.f90:1696-1706`);
      ! Z=-0.0 is deterministic and tested above, while Z=NaN NaN-propagation is covered in parity_1161_oracles.
      call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_p, 1, 0.5_dp, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, ierr_loc)
      call r3(unit_no, cnt, 'AXIS', 'get1_for_x_0p5', 'ch1', ierr_loc, res(1), dlnd(1), dlnt(1))

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_axis_locate_and_xtable_cases

   subroutine probe_get_excor7(unit_no, cnt, cid_str, rs, game)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_str
      real(dp), intent(in) :: rs, game
      real(dp) :: fxc, df_r, df_g, uxc, du_r, du_g, pxc, dp_r, dp_g, cvxc, dcv_r, dcv_g
      real(dp) :: sxc, ds_r, ds_g, pdtxc, dpdt_r, dpdt_g, pdrxc, dpdr_r, dpdr_g
      logical :: skip
      integer :: ierr_loc, s_flag
      call get_EXCOR7(rs, game, fxc, df_r, df_g, uxc, du_r, du_g, pxc, dp_r, dp_g, &
         cvxc, dcv_r, dcv_g, sxc, ds_r, ds_g, pdtxc, dpdt_r, dpdt_g, pdrxc, dpdr_r, dpdr_g, skip, ierr_loc)
      s_flag = merge(1, 0, skip)
      call r3(unit_no, cnt, 'EXCOR_TBL', cid_str, 'skip_ierr_fxc', s_flag * 100 + ierr_loc, fxc, df_r, df_g)
      if (.not. skip .and. ierr_loc == 0) then
         call r3(unit_no, cnt, 'EXCOR_TBL', cid_str, 'uxc', 0, uxc, du_r, du_g)
      end if
   end subroutine probe_get_excor7

   subroutine emit_helm_edge_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: nan_v, pinf_v, ninf_v, helm_res(num_helm_results)
      logical :: off_tbl
      integer :: ierr_loc

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)

      ! 1. include_elec_pos = .false., zbar = 0 -> triggers h_xne = 0 -> maxsd(1e-99, xne) -> H_XNE/free_e
      helm_res = 0.0_dp
      call helmeos2(1.0d7, 7.0_dp, 1.0d2, 2.0_dp, 4.0_dp, 0.0_dp, 1.0d20, 1.0d20, &
         helm_res, .true., .true., .false., off_tbl, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'noep_z0', 'p_e_xne', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_xne))

      ! 2. helmeos2 with logT = NaN / +Inf / -Inf (hits HelmTable::cell cvttsd2si at helm.o:0x32ce,0x3391!)
      helm_res = 0.0_dp
      call helmeos2(1.0d7, nan_v, 1.0d2, 2.0_dp, 1.0_dp, 1.0_dp, 1.0d20, 1.0d20, &
         helm_res, .true., .true., .true., off_tbl, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'logt_nan', 'p_e_eta', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_etaele))

      helm_res = 0.0_dp
      call helmeos2(1.0d7, pinf_v, 1.0d2, 2.0_dp, 1.0_dp, 1.0_dp, 1.0d20, 1.0d20, &
         helm_res, .true., .true., .true., off_tbl, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'logt_pinf', 'p_e_eta', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_etaele))

      helm_res = 0.0_dp
      call helmeos2(1.0d7, ninf_v, 1.0d2, 2.0_dp, 1.0_dp, 1.0_dp, 1.0d20, 1.0d20, &
         helm_res, .true., .true., .true., off_tbl, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'logt_ninf', 'p_e_eta', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_etaele))

      ! 3. Get_HELM_Results & eos_get_helm_results (h_valid = 1)
      helm_res = -123.0_dp
      call Get_HELM_Results(1.0_dp, 1.0_dp, 1.0d2, 2.0_dp, 1.0d7, 7.0_dp, 1.0d20, 1.0d20, &
         .true., .true., helm_res, off_tbl, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'get_helm_res_full', 'p_e_valid', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_valid))

      helm_res = -123.0_dp
      call eos_get_helm_results(0.7_dp, 1.0_dp, 1.0_dp, arg_not_provided, 2.0_dp, &
         arg_not_provided, 7.0_dp, 1.0d20, 1.0d20, .true., .true., helm_res, ierr_loc)
      call r3(unit_no, cnt, 'HELM_EDGE', 'eos_get_helm_logs_only', 'p_e_valid', ierr_loc, &
         helm_res(h_ptot), helm_res(h_etot), helm_res(h_valid))
   end subroutine emit_helm_edge_cases

   subroutine emit_skye_neg_and_edge_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: nan_v, pinf_v, ninf_v, neg0_v
      type(auto_diff_real_2var_order3) :: t_ad, d_ad, frad, ge, rs, fliq, fsol
      type(auto_diff_real_2var_order3) :: f_id, f_coul, f_ele, xne, eta, ph, ldt, ldr
      real(dp) :: res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: ay(2), az(2), am(2)
      integer :: ierr_loc
      character(len=128) :: rule_str

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)
      neg0_v = -0.0_dp

      ! 1. compute_F_rad (skye_ideal.f90:44 -crad*pow4(temp)/(3*den))
      frad = compute_F_rad(make_o3(1.0d7, 1.0_dp, 0.0_dp), make_o3(1.0d2, 0.0_dp, 1.0_dp))
      call rad3(unit_no, cnt, 'SKYE_NEG', 'frad_normal', 'f', 0, frad)
      frad = compute_F_rad(make_o3(0.0_dp, 0.0_dp, 0.0_dp), make_o3(1.0_dp, 0.0_dp, 0.0_dp))
      call rad3(unit_no, cnt, 'SKYE_NEG', 'frad_t0', 'f', 0, frad)
      frad = compute_F_rad(make_o3(neg0_v, 0.0_dp, 0.0_dp), make_o3(1.0_dp, 0.0_dp, 0.0_dp))
      call rad3(unit_no, cnt, 'SKYE_NEG', 'frad_tneg0', 'f', 0, frad)

      ! 2. ocp_liquid_screening & ocp_solid_screening
      ge = make_o3(1.5_dp, 1.0_dp, 0.0_dp)
      rs = make_o3(0.05_dp, 0.0_dp, 1.0_dp)
      fliq = ocp_liquid_screening_free_energy_correction(6.0_dp, 12.0_dp, ge, rs)
      call rad3(unit_no, cnt, 'SKYE_NEG', 'ocp_liq_c12', 'f', 0, fliq)
      ge = make_o3(1.0d-12, 1.0_dp, 0.0_dp)
      fliq = ocp_liquid_screening_free_energy_correction(6.0_dp, 12.0_dp, ge, rs)
      call rad3(unit_no, cnt, 'SKYE_NEG', 'ocp_liq_ge_tiny', 'f', 0, fliq)

      ge = make_o3(200.0_dp, 1.0_dp, 0.0_dp)
      rs = make_o3(1.0d-4, 0.0_dp, 1.0_dp)
      fsol = ocp_solid_screening_free_energy_correction(6.0_dp, 12.0_dp, ge, rs)
      call rad3(unit_no, cnt, 'SKYE_NEG', 'ocp_sol_high_tpt', 'f', 0, fsol)

      ! 3. pack_for_export with xnefer = 0, NaN, +Inf (skye_thermodynamics.o:0x7fe max_real_self(1e-99, xnefer))
      f_id = make_o3(-1.0d14, 1.0d5, -1.0d12)
      f_coul = make_o3(-1.0d13, 1.0d4, 1.0d11)
      frad = make_o3(-1.0d12, -1.0d5, 1.0d10)
      f_ele = make_o3(-5.0d13, 2.0d5, -5.0d11)
      t_ad = make_o3(1.0d7, 1.0_dp, 0.0_dp)
      d_ad = make_o3(1.0d2, 0.0_dp, 1.0_dp)
      eta = make_o3(1.0_dp, 0.0_dp, 0.0_dp)
      ph = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      ldt = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      ldr = make_o3(0.0_dp, 0.0_dp, 0.0_dp)

      xne = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_0', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))

      xne = make_o3(nan_v, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_nan', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))

      ! Positive S/E/Pgas state (dF/dT < 0, dF/dRho > 0) so pack_for_export reaches max_real_self(1e-99, xnefer)
      f_id = make_o3(-1.0d14, -1.0d8, 1.0d12)
      f_coul = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      frad = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      f_ele = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      xne = make_o3(0.0_dp, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_ok_0', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))
      xne = make_o3(neg0_v, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_ok_neg0', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))
      xne = make_o3(nan_v, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_ok_nan', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))
      xne = make_o3(ninf_v, 0.0_dp, 0.0_dp)
      call pack_for_export(f_id, f_coul, frad, f_ele, t_ad, d_ad, xne, eta, 12.0_dp, 6.0_dp, &
         ph, ldt, ldr, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'SKYE_NEG', 'pack_xne_ok_ninf', 'lnfree_e', ierr_loc, res(i_lnfree_e), dlnd(i_lnfree_e), dlnt(i_lnfree_e))

      ! 4. finite nonideal_corrections mix + solid_mixing_rule_correction hitting maxsd(eps, ca_i + ca_j)
      ay = [0.6_dp, 0.4_dp]
      az = [6.0_dp, 8.0_dp]
      am = [12.0_dp, 16.0_dp]
      rule_str = 'PC'
      call nonideal_corrections(2, ay, az, am, 150.0_dp, 200.0_dp, rule_str, &
         make_o3(1.0d6, 0.0_dp, 1.0_dp), make_o3(1.0d7, 1.0_dp, 0.0_dp), &
         make_o3(3.0d29, 0.0_dp, 0.5_dp*6.022d23), 14.0_dp, f_coul, ldt, ldr, ph)
      call rad3(unit_no, cnt, 'SKYE_NEG', 'nonideal_mix', 'df', 0, f_coul)
      ay = [1.0d-45, 1.0d-45]
      fsol = solid_mixing_rule_correction(rule_str, 2, ay, az, make_o3(200.0_dp, 1.0_dp, 0.0_dp))
      call rad3(unit_no, cnt, 'SKYE_NEG', 'solid_mix_eps', 'f', 0, fsol)
   end subroutine emit_skye_neg_and_edge_cases

   subroutine emit_pc_neg_and_1162_cases(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      real(dp) :: nan_v, pinf_v, ninf_v, neg0_v
      type(auto_diff_real_2var_order1) :: x, xmax, fp, fm, f_in, df, dff
      type(auto_diff_real_2var_order1) :: temp, chi, eta, tpt, gami, rs, game
      type(auto_diff_real_2var_order1) :: dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht
      type(auto_diff_real_2var_order1) :: w0, w0x, w0t, w0xx, w0tt, w0xt, w1, w1x, w1t, w1xx, w1tt, w1xt
      type(auto_diff_real_2var_order1) :: w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt
      type(auto_diff_real_2var_order1) :: fv, u, p, cv, s, pdt, pdr, u1
      integer :: ierr_loc, n, lat

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)
      neg0_v = -0.0_dp

      ! 1. FERMI10 (#1160): xmax=NaN/0/3, x=NaN/+Inf/-Inf/-0
      call probe_fermi10(unit_no, cnt, 'fermi10_nom', make_o1(1.0_dp, 1.0_dp, 0.0_dp), make_o1(5.0_dp, 0.0_dp, 0.0_dp))
      call probe_fermi10(unit_no, cnt, 'fermi10_xmax1', make_o1(1.0_dp, 1.0_dp, 0.0_dp), make_o1(1.0_dp, 0.0_dp, 0.0_dp))
      call probe_fermi10(unit_no, cnt, 'fermi10_xmax_nan', make_o1(1.0_dp, 1.0_dp, 0.0_dp), make_o1(nan_v, 0.0_dp, 0.0_dp))
      call probe_fermi10(unit_no, cnt, 'fermi10_x_pinf', make_o1(pinf_v, 1.0_dp, 0.0_dp), make_o1(20.0_dp, 0.0_dp, 0.0_dp))
      call probe_fermi10(unit_no, cnt, 'fermi10_x_ninf', make_o1(ninf_v, 1.0_dp, 0.0_dp), make_o1(20.0_dp, 0.0_dp, 0.0_dp))

      ! 2. FITION9 (unary neg on cv at GAMI=1 and GAMI=sqrt(0.0037))
      gami = make_o1(1.0_dp, 1.0_dp, 0.0_dp)
      call FITION9(gami, fv, u, p, cv, pdt, pdr)
      call rad1(unit_no, cnt, 'PC_NEG', 'fition9_gami1', 'cv', 0, cv)
      gami = make_o1(sqrt(0.0037_dp), 0.0_dp, 0.0_dp)
      call FITION9(gami, fv, u, p, cv, pdt, pdr)
      call rad1(unit_no, cnt, 'PC_NEG', 'fition9_g2root', 'cv', 0, cv)

      ! 3. FSCRliq8 & FSCRsol8 (RS=0 + zero derivatives)
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp); game = make_o1(2.0_dp, 0.0_dp, 1.0_dp)
      call FSCRliq8(rs, game, 6.0_dp, fv, u, p, cv, pdt, pdr, ierr_loc)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_liq_nom', 'f', ierr_loc, fv)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_liq_nom', 'cv', ierr_loc, cv)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_liq_nom', 'pdt', ierr_loc, pdt)

      gami = make_o1(200.0_dp, 0.0_dp, 1.0_dp); tpt = make_o1(1.5_dp, 1.0_dp, 0.0_dp)
      call FSCRsol8(rs, gami, 6.0_dp, tpt, fv, u, p, s, cv, pdt, pdr, ierr_loc)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_sol_nom', 'f', ierr_loc, fv)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_sol_nom', 's', ierr_loc, s)
      call rad1(unit_no, cnt, 'PC_NEG', 'fscr_sol_nom', 'cv', ierr_loc, cv)

      ! 4. EXCOR7 analytic outside EXCOR7 table (log10(game)=-3 < -2, theta=27.15 > 0.04)
      rs = make_o1(0.05_dp, 1.0_dp, 0.0_dp); game = make_o1(1.0d-3, 0.0_dp, 1.0_dp)
      call EXCOR7(rs, game, fv, u, p, cv, s, pdt, pdr)
      call rad1(unit_no, cnt, 'PC_NEG', 'excor7_analytic_hi', 'f', 0, fv)
      call rad1(unit_no, cnt, 'PC_NEG', 'excor7_analytic_hi', 'cv', 0, cv)

      ! 5. ELECT11b & SOMMERF & BLIN9b (#1162 + neg)
      temp = make_o1(1.0d-4, 1.0_dp, 0.0_dp); chi = make_o1(30.0_dp, 0.0_dp, 1.0_dp)
      call ELECT11b(temp, chi, dens, fe, pe, ue, se, cve, chite, chire, ddh, ddt, ddhh, ddtt, ddht)
      call rad1(unit_no, cnt, 'PC1162', 'elect11b_deg', 'dens', 0, dens)
      call rad1(unit_no, cnt, 'PC1162', 'elect11b_deg', 'fe', 0, fe)
      call rad1(unit_no, cnt, 'PC1162', 'elect11b_deg', 'se', 0, se)

      temp = make_o1(1.0d-5, 1.0_dp, 0.0_dp); chi = make_o1(1.0d-4, 0.0_dp, 1.0_dp)
      call BLIN9b(temp, chi, w0, w0x, w0t, w0xx, w0tt, w0xt, &
         w1, w1x, w1t, w1xx, w1tt, w1xt, w2, w2x, w2t, w2xx, w2tt, w2xt, w0xxx, w0xtt, w0xxt)
      call rad1(unit_no, cnt, 'PC1162', 'blin9b_clamp', 'chi_out', 0, chi)
      call rad1(unit_no, cnt, 'PC1162', 'blin9b_clamp', 'w0', 0, w0)
      call rad1(unit_no, cnt, 'PC1162', 'blin9b_clamp', 'w0tt', 0, w0tt)

      ! 6. FERINV7 inout f clamp & normal
      do n = 0, 3
         f_in = make_o1(-1.0_dp, 1.0_dp, 0.0_dp)
         call FERINV7(f_in, n, x, df, dff)
         call rad1(unit_no, cnt, 'PC1162', 'ferinv7_clamp_n'//achar(48+n), 'f_out', 0, f_in)
         call rad1(unit_no, cnt, 'PC1162', 'ferinv7_clamp_n'//achar(48+n), 'x', 0, x)
      end do

      ! 7. HLfit12 inout eta clamp + FHARM12 (uses clamped tpt for E0!)
      do lat = 1, 2
         eta = make_o1(1.0d-100, 1.0_dp, 0.0_dp)
         call HLfit12(eta, fv, u, cv, s, u1, lat)
         call rad1(unit_no, cnt, 'PC1162', 'hlfit12_tiny_lat'//achar(48+lat), 'eta_out', 0, eta)
         call rad1(unit_no, cnt, 'PC1162', 'hlfit12_tiny_lat'//achar(48+lat), 'f', 0, fv)
         call rad1(unit_no, cnt, 'PC1162', 'hlfit12_tiny_lat'//achar(48+lat), 'u1', 0, u1)
      end do
      gami = make_o1(200.0_dp, 0.0_dp, 1.0_dp)
      tpt = make_o1(1.0d-100, 1.0_dp, 0.0_dp)
      call FHARM12(gami, tpt, fv, u, p, cv, s, pdt, pdr)
      call rad1(unit_no, cnt, 'PC1162', 'fharm12_tiny_tpt', 'f', 0, fv)
      call rad1(unit_no, cnt, 'PC1162', 'fharm12_tiny_tpt', 'u', 0, u)
      call rad1(unit_no, cnt, 'PC1162', 'fharm12_tiny_tpt', 'tpt_out', 0, tpt)
   end subroutine emit_pc_neg_and_1162_cases

   subroutine probe_fermi10(unit_no, cnt, cid_str, x, xmax)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_str
      type(auto_diff_real_2var_order1), intent(in) :: x
      type(auto_diff_real_2var_order1) :: xmax
      type(auto_diff_real_2var_order1) :: fp, fm, xm_loc
      xm_loc = xmax
      call FERMI10(x, xm_loc, fp, fm)
      call rad1(unit_no, cnt, 'FERMI10', cid_str, 'fp', 0, fp)
      call rad1(unit_no, cnt, 'FERMI10', cid_str, 'fm', 0, fm)
      call rad1(unit_no, cnt, 'FERMI10', cid_str, 'xmax_out', 0, xm_loc)
   end subroutine probe_fermi10

   subroutine emit_eoslib_helpers(unit_no, cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: cnt
      integer :: eh, ierr_loc, k, comp_id
      real(dp) :: nan_v, pinf_v, neg0_v
      real(dp) :: ab, zb, rho, lrho, t, lt, p, lp, en, le, pr, ent, gam
      real(dp) :: t_out, lt_out, dlnt_dlne, dlnt_dlnd, dlnp_dlne, dlnp_dlnd
      real(dp) :: res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: xa(7), ddxa_2(num_eos_d_dxa_results, 7), alfa, dat, dar
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      integer, parameter :: comps(7) = [i_eos_HELM, i_eos_OPAL_SCVH, i_eos_FreeEOS, i_eos_PC, i_eos_Skye, i_eos_CMS, i_eos_ideal]
      real(dp), parameter :: c_rho(7) = [1.0d4, 1.0d-2, 1.0d-2, 1.0d6, 1.0d6, 10.0_dp, 1.0d-8]
      real(dp), parameter :: c_t(7)   = [1.0d8, 1.0d5,  1.0d6,  1.0d7, 1.0d8, 3.33d7,  1.0d4]
      character(len=8), parameter :: c_name(7) = ['helm    ', 'opal    ', 'freeeos ', 'pc      ', 'skye    ', 'cms     ', 'ideal   ']

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      neg0_v = -0.0_dp

      ! 1. Radiation_Pressure & Radiation_Energy
      call r3(unit_no, cnt, 'EOSLIB', 'rad_1e7', 'p_e', 0, Radiation_Pressure(1.0d7), Radiation_Energy(1.0d7), 0.0_dp)
      call r3(unit_no, cnt, 'EOSLIB', 'rad_neg0', 'p_e', 0, Radiation_Pressure(neg0_v), Radiation_Energy(neg0_v), 0.0_dp)
      call r3(unit_no, cnt, 'EOSLIB', 'rad_nan', 'p_e', 0, Radiation_Pressure(nan_v), Radiation_Energy(nan_v), 0.0_dp)
      call r3(unit_no, cnt, 'EOSLIB', 'rad_pinf', 'p_e', 0, Radiation_Pressure(pinf_v), Radiation_Energy(pinf_v), 0.0_dp)

      ! 2. eos_gamma_* algebra & full eos_gamma_DE/PT/DT_get
      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      ab = 1.3_dp; zb = 1.1_dp; rho = 1.0d-3; p = 1.0d12; t = 5.0d6; gam = 5.0_dp / 3.0_dp
      call eos_gamma_DP_get_ET(ab, rho, p, gam, en, t_out, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_dp_et', 'e_t', ierr_loc, en, t_out, 0.0_dp)
      call eos_gamma_DE_get_PT(ab, rho, en, gam, p, t_out, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_de_pt', 'p_t', ierr_loc, p, t_out, 0.0_dp)
      call eos_gamma_DT_get_P_energy(ab, rho, t, gam, p, en, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_dt_pe', 'p_e', ierr_loc, p, en, 0.0_dp)
      call eos_gamma_PRho_get_T_energy(ab, p, rho, gam, t_out, en, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_prho_te', 't_e', ierr_loc, t_out, en, 0.0_dp)
      call eos_gamma_PT_get_rho_energy(ab, p, t, gam, rho, en, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_pt_re', 'rho_e', ierr_loc, rho, en, 0.0_dp)

      ! eos_gamma_DE_get: normal + nonzero log10E passthrough + rho<=0 inout canary preservation
      res = 42.0_dp; dlnd = 42.0_dp; dlnt = 42.0_dp
      call eos_gamma_DE_get(eh, ab, 1.0d15, 15.0_dp, 1.0d-3, -3.0_dp, gam, &
         t_out, lt_out, res, dlnd, dlnt, dlnt_dlne, dlnt_dlnd, dlnp_dlne, dlnp_dlnd, ierr_loc)
      call r3(unit_no, cnt, 'GAMMA_DE', 'norm', 't_lt_ch26', ierr_loc, t_out, lt_out, res(26))
      call r3(unit_no, cnt, 'GAMMA_DE', 'norm', 'ch2_lne', ierr_loc, res(i_lnE), res(i_lnPgas), res(i_lnS))

      res = 42.0_dp; dlnd = 42.0_dp; dlnt = 42.0_dp
      call eos_gamma_DE_get(eh, ab, 1.0d15, 15.5_dp, 1.0d-3, -3.0_dp, gam, &
         t_out, lt_out, res, dlnd, dlnt, dlnt_dlne, dlnt_dlnd, dlnp_dlne, dlnp_dlnd, ierr_loc)
      call r3(unit_no, cnt, 'GAMMA_DE', 'custom_loge', 'ch2_lne', ierr_loc, res(i_lnE), res(i_lnPgas), res(i_lnS))

      res = 42.0_dp; dlnd = 42.0_dp; dlnt = 42.0_dp
      call eos_gamma_DE_get(eh, ab, 1.0d15, 15.0_dp, -1.0_dp, 0.0_dp, gam, &
         t_out, lt_out, res, dlnd, dlnt, dlnt_dlne, dlnt_dlnd, dlnp_dlne, dlnp_dlnd, ierr_loc)
      call r3(unit_no, cnt, 'GAMMA_DE', 'neg_rho', 'ch1_ch26', ierr_loc, res(1), res(26), dlnd(1))

      ! eos_gamma_PT_get & eos_gamma_DT_get
      res = -7.0_dp; dlnd = -7.0_dp; dlnt = -7.0_dp
      call eos_gamma_PT_get(eh, ab, 1.0d12, 12.0_dp, 5.0d6, log10(5.0d6), gam, rho, lrho, res, dlnd, dlnt, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_pt_get', 'rho_lrho_ch1', ierr_loc, rho, lrho, res(1))

      res = -7.0_dp; dlnd = -7.0_dp; dlnt = -7.0_dp
      call eos_gamma_DT_get(eh, ab, 1.0d-3, -3.0_dp, 5.0d6, log10(5.0d6), gam, res, dlnd, dlnt, p, pr, en, ent, ierr_loc)
      call r3(unit_no, cnt, 'EOSLIB', 'gamma_dt_get', 'pgas_prad_e', ierr_loc, p, pr, en)
      call r1(unit_no, cnt, 'EOSLIB', 'gamma_dt_get', 's', ierr_loc, ent)

      ! 3. eosDT_get_component across all 7 components
      call setup_7sp(cid, niso)
      xa = [0.70_dp, 0.28_dp, 0.01_dp, 0.002_dp, 0.005_dp, 0.002_dp, 0.001_dp]
      rq% use_CMS = .true.
      do k = 1, 7
         res = 0.0_dp; dlnd = 0.0_dp; dlnt = 0.0_dp; ddxa_2 = 0.0_dp
         call eosDT_get_component(eh, comps(k), 7, cid, niso, xa, &
            c_rho(k), log10(c_rho(k)), c_t(k), log10(c_t(k)), &
            res, dlnd, dlnt, ddxa_2, ierr_loc)
         call r3(unit_no, cnt, 'COMP', trim(c_name(k)), 'ch1_pgas', ierr_loc, res(i_lnPgas), dlnd(i_lnPgas), dlnt(i_lnPgas))
         call r3(unit_no, cnt, 'COMP', trim(c_name(k)), 'ch2_e', ierr_loc, res(i_lnE), dlnd(i_lnE), dlnt(i_lnE))
         call r3(unit_no, cnt, 'COMP', trim(c_name(k)), 'frac', ierr_loc, res(i_frac_HELM + k - 1), ddxa_2(1, 1), ddxa_2(2, 1))
      end do

      ! 4. get_PT_args
      call get_PT_args(1.0d12, arg_not_provided, arg_not_provided, 6.0_dp, p, lp, t, lt, ierr_loc)
      call r3(unit_no, cnt, 'PT_ARGS', 'pgas_logt', 'p_lp_t', ierr_loc, p, lp, t)
      call get_PT_args(arg_not_provided, 12.0_dp, 1.0d6, arg_not_provided, p, lp, t, lt, ierr_loc)
      call r3(unit_no, cnt, 'PT_ARGS', 'logp_t', 'p_t_lt', ierr_loc, p, t, lt)
      call get_PT_args(arg_not_provided, arg_not_provided, 1.0d6, 6.0_dp, p, lp, t, lt, ierr_loc)
      call r1(unit_no, cnt, 'PT_ARGS', 'missing_p', 'ierr', ierr_loc, 0.0_dp)

      ! 5. get_ideal_alfa sentinel check (DECISIONS #83 measure whether ierr is untouched!)
      ierr_loc = 999
      call get_ideal_alfa(rq, 0.0_dp, 5.0_dp, 0.02_dp, 1.3_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'IDEAL_ALFA', 'sentinel_999', 'alfa', ierr_loc, alfa, dat, dar)
      ierr_loc = -1
      call get_ideal_alfa(rq, 0.0_dp, 5.0_dp, 0.02_dp, 1.3_dp, 1.1_dp, alfa, dat, dar, ierr_loc)
      call r3(unit_no, cnt, 'IDEAL_ALFA', 'sentinel_neg1', 'alfa', ierr_loc, alfa, dat, dar)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_eoslib_helpers

end program gen_eos_parity_1254_oracles
