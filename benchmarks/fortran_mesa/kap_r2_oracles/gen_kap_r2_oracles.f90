! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 kap Round 2 wide-grid bit-exact parity oracle generator.
! Covers all non-bundle-blocked kap routines across every option, switch,
! edge value, and synthetic OP4STARS/cubic_interpolator paths.

program gen_kap_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int32, int64
   use const_def, only: dp, mesa_data_dir, strlen
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_def, only: chem_isos, num_chem_isos
   use chem_lib, only: chem_init
   use kap_def
   use kap_lib
   use kap_ctrls_io, only: read_namelist, write_namelist, get_kap_controls, set_kap_controls
   use kap_eval, only: get_kap_Results, get_kap_Results_blend_T, &
      combine_rad_with_conduction, Compton_Opacity
   use kap_eval_fixed, only: Get1_kap_fixed_metal_Results
   use kap_eval_co, only: Get1_kap_CO_Results
   use kap_eval_support, only: Do_Kap_Interpolations, locate_logR, locate_logT
   use condint, only: init_potekhin, do_electron_conduction
   use kap_aesopus, only: kap_aesopus_init, AESOPUS_get
   use kapcn, only: kapCN_init, kapCN_get
   use load_kap, only: setup_kap_tables, load_one
   use load_co_kap, only: Setup_Kap_CO_Tables, load_one_CO, get_dX_lookup
   use cubic_interpolator, only: interpolator
   use op_eval_mombarg, only: interpolate_kappa
   use other_elect_cond_opacity, only: null_other_elect_cond_opacity
   use other_compton_opacity, only: null_other_compton_opacity
   use other_radiative_opacity, only: null_other_radiative_opacity

   implicit none

   character(len=512) :: out_path, data_root, cache_dir, ctrl_dir
   character(len=256) :: sdk_ver, fflags_str
   integer :: out_unit, ierr, h_main
   type(Kap_General_Info), pointer :: rq
   integer(int64), parameter :: NEG_ZERO_I64 = int(z'8000000000000000', int64)

   call get_arg_or_default(1, 'mesa_26_4_1_kap_r2_oracles.tsv', out_path)
   call get_env_or_fail('ORACLE_DATA_DIR', data_root)
   call get_env_or_fail('MESA_CACHES_DIR', cache_dir)
   call get_env_or_fail('ORACLE_CTRL_DIR', ctrl_dir)
   call get_env_or_default('MESASDK_VERSION_STR', 'unknown', sdk_ver)
   call get_env_or_default('ORACLE_FFLAGS', 'unknown', fflags_str)

   cache_dir = trim(cache_dir) // '/kap_cache'

   call math_init()
   call const_init(trim(data_root), ierr)
   if (ierr /= 0) stop 'const_init failed'
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'

   call kap_init(.true., trim(cache_dir), ierr)
   if (ierr /= 0) stop 'kap_init failed'
   ! Idempotence check
   call kap_init(.true., trim(cache_dir), ierr)
   if (ierr /= 0) stop 'kap_init second call failed'

   open(newunit=out_unit, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output TSV'

   write(out_unit, '(a)') '# MESA 26.4.1 kap Round 2 wide-grid parity oracle vectors'
   write(out_unit, '(a)') '# mesa_version=26.4.1'
   write(out_unit, '(a)') '# math_backend=CRMATH'
   write(out_unit, '(a)') '# sdk=' // trim(sdk_ver)
   write(out_unit, '(a)') '# fflags=' // trim(fflags_str)
   write(out_unit, '(a)') '# fields=TAG<tab>payload... (64-bit IEEE Z16.16, 32-bit IEEE Z8.8)'

   call emit_other_section(out_unit)
   call emit_ctrl_section(out_unit, trim(ctrl_dir), h_main)
   call emit_condint_section(out_unit, h_main)
   call emit_loaders_and_interp_section(out_unit, h_main)
   call emit_fixed_section(out_unit, h_main)
   call emit_co_section(out_unit, h_main)
   call emit_blend_hight_section(out_unit, h_main)
   call emit_aesopus_section(out_unit, h_main)
   call emit_kapcn_section(out_unit)
   call emit_cubic_interp_section(out_unit)
   call emit_op_params_args_section(out_unit)
   call emit_op_load_scalar_section(out_unit)
   call emit_op_synth_sections(out_unit, h_main)

   close(out_unit)

contains

   subroutine get_arg_or_default(idx, fallback, res)
      integer, intent(in) :: idx
      character(len=*), intent(in) :: fallback
      character(len=*), intent(out) :: res
      integer :: l
      if (command_argument_count() >= idx) then
         call get_command_argument(idx, res, l, ierr)
      else
         res = fallback
      end if
   end subroutine get_arg_or_default

   subroutine get_env_or_fail(name, val)
      character(len=*), intent(in) :: name
      character(len=*), intent(out) :: val
      integer :: l, st
      call get_environment_variable(name, val, length=l, status=st)
      if (st /= 0 .or. l == 0) then
         write(*,*) 'Missing required env var: ', name
         stop 2
      end if
   end subroutine get_env_or_fail

   subroutine get_env_or_default(name, fallback, val)
      character(len=*), intent(in) :: name, fallback
      character(len=*), intent(out) :: val
      integer :: l, st
      call get_environment_variable(name, val, length=l, status=st)
      if (st /= 0 .or. l == 0) val = fallback
   end subroutine get_env_or_default

   function h64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      write(s, '(Z16.16)') transfer(x, 0_int64)
   end function h64

   function h32(x) result(s)
      real, intent(in) :: x
      character(len=8) :: s
      write(s, '(Z8.8)') transfer(x, 0_int32)
   end function h32

   function neg_zero_dp() result(x)
      real(dp) :: x
      x = transfer(NEG_ZERO_I64, 0.0_dp)
   end function neg_zero_dp

   subroutine emit_other_section(u)
      integer, intent(in) :: u
      real(dp) :: k1, dr1, dt1, fl, fh, ft
      integer :: ie
      real(dp) :: inputs(4)
      integer :: j

      inputs = [0.0_dp, neg_zero_dp(), tiny(1.0_dp), huge(1.0_dp)]
      do j = 1, 4
         call null_other_compton_opacity(1, 1.0_dp, 1.0d7, inputs(j), 0.0_dp, 0.0_dp, -5.0_dp, 0.0_dp, 0.0_dp, k1, dr1, dt1, ie)
         write(u, '(a,a,a,a,i0)') 'OTHER', char(9), 'compton', char(9), ie
         call null_other_elect_cond_opacity(1, 1.0_dp, inputs(j), 5.0_dp, k1, dr1, dt1, ie)
         write(u, '(a,a,a,a,i0)') 'OTHER', char(9), 'cond', char(9), ie
         call null_other_radiative_opacity(1, 0.7_dp, 0.02_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, inputs(j), 5.0_dp, &
            fl, fh, ft, k1, dr1, dt1, ie)
         write(u, '(a,a,a,a,i0)') 'OTHER', char(9), 'rad', char(9), ie
      end do
   end subroutine emit_other_section

   subroutine emit_ctrl_section(u, cdir, hmain)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cdir
      integer, intent(out) :: hmain
      integer :: i, ha, hb, ie
      character(len=256) :: val_str, nml_file
      real(dp) :: parsed_val
      type(Kap_General_Info), pointer :: rqa, rqb

      ! KapDef metadata
      do i = 1, num_op_mono_elements
         write(u, '(a,a,i0,a,i0,a,a,a,a)') 'KAP_DEF_EL', char(9), i, char(9), op_mono_element_Z(i), &
            char(9), op_mono_element_name(i), char(9), h64(op_mono_element_mass(i))
      end do
      do i = 1, kap_options_max
         write(u, '(a,a,i0,a,i0,a,i0,a,a,a,a)') 'KAP_DEF_OPT', char(9), i, char(9), &
            num_kap_Xs(i), char(9), num_kap_Zs(i), char(9), h64(kap_Xs(1, i)), char(9), h64(kap_Zs(2, i))
      end do
      do i = 1, 30
         write(u, '(a,a,i0,a,a)') 'KAP_DEF_OPLIBX', char(9), i, char(9), h64(kap_Xs(i, kap_oplib_gs98))
      end do
      do i = 1, 41
         write(u, '(a,a,i0,a,a,a,i0)') 'KAP_DEF_OPLIBZ', char(9), i, char(9), &
            h64(kap_Zs(i, kap_oplib_gs98)), char(9), num_kap_Xs_for_this_Z(i, kap_oplib_gs98)
      end do
      do i = 1, 7
         write(u, '(a,a,i0,a,a)') 'KAP_DEF_FREED', char(9), i, char(9), h64(kap_lowT_Zs(i, kap_lowT_Freedman11))
      end do

      ha = alloc_kap_handle_using_inlist('inlist_r2_sample', ie)
      if (ie /= 0) stop 'alloc inlist_r2_sample failed'
      call kap_ptr(ha, rqa, ie)
      if (ie /= 0) stop 'kap_ptr ha failed'
      call emit_rq_row(u, 'sample', rqa)

      call kap_set_control_namelist(ha, 'Zbase', '0.025d0', ie)
      if (ie /= 0) stop 'kap_set_control_namelist Zbase failed'
      call kap_set_control_namelist(ha, 'kap_ctrl(3)', '-3.25d0', ie)
      if (ie /= 0) stop 'kap_set_control_namelist kap_ctrl(3) failed'
      call kap_get_control_namelist(ha, 'Zbase', val_str, ie)
      if (ie /= 0) stop 'kap_get_control_namelist Zbase failed'
      read(val_str, *) parsed_val
      write(u, '(a,a,a)') 'CTRL_GET', char(9), h64(parsed_val)

      nml_file = trim(cdir) // '/written_kap.nml'
      call write_namelist(ha, trim(nml_file), ie)
      if (ie /= 0) stop 'write_namelist failed'

      hb = alloc_kap_handle_using_inlist(trim(nml_file), ie)
      if (ie /= 0) stop 'alloc written_kap.nml failed'
      call kap_ptr(hb, rqb, ie)
      call emit_rq_row(u, 'roundtrip', rqb)

      ! Also test read_namelist / set_kap_controls / get_kap_controls directly
      call set_kap_controls(rqb, 'kap_Type2_full_off_X', '0.68d0', ie)
      if (ie /= 0) stop 'set_kap_controls failed'
      call get_kap_controls(rqb, 'kap_Type2_full_off_X', val_str, ie)
      if (ie /= 0) stop 'get_kap_controls failed'
      read(val_str, *) parsed_val
      write(u, '(a,a,a)') 'CTRL_SETGET', char(9), h64(parsed_val)

      call read_namelist(hb, '', ie)
      if (ie /= 0) stop 'read_namelist empty failed'
      call emit_rq_row(u, 'defaults', rqb)

      hmain = alloc_kap_handle_using_inlist('', ie)
      if (ie /= 0) stop 'alloc hmain failed'
      call kap_setup_tables(hmain, ie)
      if (ie /= 0) stop 'kap_setup_tables hmain failed'
      call free_kap_handle(ha)
      call free_kap_handle(hb)
   end subroutine emit_ctrl_section

   subroutine emit_rq_row(u, label, p)
      integer, intent(in) :: u
      character(len=*), intent(in) :: label
      type(Kap_General_Info), pointer :: p
      integer :: b2i
      write(u, '(a,11(a,a),5(a,i0),6(a,a),3(a,i0))') 'CTRL_STATE', &
         char(9), trim(label), &
         char(9), h64(p% Zbase), &
         char(9), h64(p% kap_blend_logT_upper_bdy), &
         char(9), h64(p% kap_blend_logT_lower_bdy), &
         char(9), h64(p% kap_Type2_full_off_X), &
         char(9), h64(p% kap_Type2_full_on_X), &
         char(9), h64(p% kap_Type2_full_off_dZ), &
         char(9), h64(p% kap_Type2_full_on_dZ), &
         char(9), h64(p% kap_ctrl(1)), &
         char(9), h64(p% kap_ctrl(2)), &
         char(9), h64(p% kap_ctrl(3)), &
         char(9), p% kap_option, &
         char(9), p% kap_CO_option, &
         char(9), p% kap_lowT_option, &
         char(9), p% kap_integer_ctrl(1), &
         char(9), p% kap_integer_ctrl(3), &
         char(9), merge('1', '0', p% cubic_interpolation_in_X), &
         char(9), merge('1', '0', p% cubic_interpolation_in_Z), &
         char(9), merge('1', '0', p% include_electron_conduction), &
         char(9), merge('1', '0', p% use_blouin_conductive_opacities), &
         char(9), merge('1', '0', p% use_Zbase_for_Type1), &
         char(9), merge('1', '0', p% use_Type2_opacities), &
         char(9), merge(1, 0, p% kap_logical_ctrl(1)), &
         char(9), merge(1, 0, p% kap_logical_ctrl(2)), &
         char(9), merge(1, 0, p% show_info)
   end subroutine emit_rq_row

   subroutine emit_condint_section(u, hmain)
      integer, intent(in) :: u, hmain
      integer :: ie, ibl, iz, ir, it
      real(dp) :: zbs(10), lrhos(7), lts(6), kap, dlr, dlt, zb, lr, lt
      type(Kap_General_Info), pointer :: p

      call init_potekhin(ie)
      if (ie /= 0) stop 'init_potekhin failed'
      call kap_ptr(hmain, p, ie)

      zbs = [0.0_dp, neg_zero_dp(), 0.5_dp, 1.0_dp, 1.5_dp, 2.0_dp, 2.5_dp, 3.0_dp, 12.0_dp, 100.0_dp]
      lrhos = [-8.0_dp, -6.0_dp, neg_zero_dp(), 0.0_dp, 5.45_dp, 11.5_dp, 12.5_dp]
      lts = [2.5_dp, 3.0_dp, 5.5_dp, 8.40_dp, 10.0_dp, 10.5_dp]

      do ibl = 0, 1
         p% use_blouin_conductive_opacities = (ibl == 1)
         do iz = 1, size(zbs)
            zb = zbs(iz)
            do ir = 1, size(lrhos)
               lr = lrhos(ir)
               do it = 1, size(lts)
                  lt = lts(it)
                  call do_electron_conduction(p, zb, lr, lt, kap, dlr, dlt, ie)
                  write(u, '(a,a,i0,6(a,a),a,i0)') 'COND', char(9), ibl, &
                     char(9), h64(zb), char(9), h64(lr), char(9), h64(lt), &
                     char(9), h64(kap), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
               end do
            end do
         end do
      end do
      p% use_blouin_conductive_opacities = .false.
   end subroutine emit_condint_section

   subroutine emit_loaders_and_interp_section(u, hmain)
      integer, intent(in) :: u, hmain
      integer :: ie, opt, co_opt, lt_opt, iz, ix, ir, jt, k, ii, jj
      type(Kap_General_Info), pointer :: p
      type(Kap_Z_Table), dimension(:), pointer :: zt
      type(Kap_CO_Z_Table), dimension(:), pointer :: cozt
      real(dp) :: fval, dfx, dfy, r0, rr, r1, t0, tt, t1, dxl
      real(dp) :: dx_vals(6), z_vals(3)
      real(dp) :: rf(2), tf(2)

      call kap_ptr(hmain, p, ie)

      ! Load representative Type1 sets via setup_kap_tables + load_one cache reload
      do opt = 1, 6
         p% kap_option = opt
         p% kap_CO_option = kap_CO_gn93
         p% kap_lowT_option = kap_lowT_fa05_gs98
         call setup_kap_tables(p, .true., .false., ie)
         if (ie /= 0) stop 'setup_kap_tables failed'
      end do
      ! Load remaining oplib + lowT sets
      do opt = 7, 9
         p% kap_option = opt
         call setup_kap_tables(p, .true., .true., ie)
         if (ie /= 0) stop 'setup_kap_tables oplib failed'
      end do
      do lt_opt = 3, 6
         p% kap_lowT_option = lt_opt
         p% kap_option = kap_gs98
         call setup_kap_tables(p, .true., .false., ie)
         if (ie /= 0) stop 'setup_kap_tables lowT failed'
      end do
      do co_opt = 1, 3
         p% kap_CO_option = co_opt
         call Setup_Kap_CO_Tables(p, kap_CO_z_tables(co_opt)% ar, .true., .false., ie)
         if (ie /= 0) stop 'Setup_Kap_CO_Tables failed'
      end do

      ! Re-invoke load_one and load_one_CO with use_cache=.true. to cover binary cache read path
      p% kap_option = kap_gs98
      p% kap_CO_option = kap_CO_gs98
      zt => kap_z_tables(kap_gs98)% ar
      call load_one(p, zt, 8, 6, zt(8)% x_tables(6)% X, zt(8)% Z, .false., ie)
      if (ie /= 0) stop 'load_one cache reload failed'
      cozt => kap_CO_z_tables(kap_CO_gs98)% ar
      call load_one_CO(p, cozt, 5, 4, .false., ie)
      if (ie /= 0) stop 'load_one_CO cache reload failed'

      ! Emit LOAD_FIX metadata & kap1 samples (bundled sets opt = 1..5)
      do opt = 1, 5
         p% kap_option = opt
         zt => kap_z_tables(opt)% ar
         iz = min(8, num_kap_Zs(opt))
         ix = min(6, zt(iz)% num_Xs)
         if (zt(iz)% x_tables(ix)% not_loaded_yet) then
            call load_one(p, zt, iz, ix, zt(iz)% x_tables(ix)% X, zt(iz)% Z, .false., ie)
            if (ie /= 0) stop 'load_one opt failed'
         end if
         write(u, '(a,a,a,2(a,i0),6(a,a),2(a,i0),8(a,a))') 'LOAD_FIX', char(9), trim(kap_option_str(opt)), &
            char(9), iz, char(9), ix, &
            char(9), h64(zt(iz)% x_tables(ix)% X), char(9), h64(zt(iz)% x_tables(ix)% Z), &
            char(9), h64(zt(iz)% x_tables(ix)% logR_min), char(9), h64(zt(iz)% x_tables(ix)% logR_max), &
            char(9), h64(zt(iz)% x_tables(ix)% logT_min), char(9), h64(zt(iz)% x_tables(ix)% logT_max), &
            char(9), zt(iz)% x_tables(ix)% ili_logRs, char(9), zt(iz)% x_tables(ix)% ili_logTs, &
            char(9), h64(zt(iz)% x_tables(ix)% logRs(1)), &
            char(9), h64(zt(iz)% x_tables(ix)% logRs(zt(iz)% x_tables(ix)% num_logRs)), &
            char(9), h64(zt(iz)% x_tables(ix)% logTs(1)), &
            char(9), h64(zt(iz)% x_tables(ix)% logTs(zt(iz)% x_tables(ix)% num_logTs)), &
            char(9), h64(zt(iz)% x_tables(ix)% kap1(1)), &
            char(9), h64(zt(iz)% x_tables(ix)% kap1(2)), &
            char(9), h64(zt(iz)% x_tables(ix)% kap1(3)), &
            char(9), h64(zt(iz)% x_tables(ix)% kap1(4))
      end do
      p% kap_option = kap_gs98

      ! Emit LOAD_CO metadata
      do co_opt = 1, 3
         cozt => kap_CO_z_tables(co_opt)% ar
         iz = 5; ix = 4
         write(u, '(a,a,a,4(a,i0),10(a,a),2(a,i0),8(a,a),4(a,i0))') 'LOAD_CO', char(9), trim(kap_CO_option_str(co_opt)), &
            char(9), iz, char(9), ix, &
            char(9), cozt(iz)% x_tables(ix)% num_CO_tables, char(9), cozt(iz)% x_tables(ix)% num_dXC_gt_dXO, &
            char(9), h64(cozt(iz)% Zbase), char(9), h64(cozt(iz)% Zfrac_C), &
            char(9), h64(cozt(iz)% Zfrac_N), char(9), h64(cozt(iz)% Zfrac_O), char(9), h64(cozt(iz)% Zfrac_Ne), &
            char(9), h64(cozt(iz)% x_tables(ix)% X), &
            char(9), h64(cozt(iz)% x_tables(ix)% logR_min), char(9), h64(cozt(iz)% x_tables(ix)% logR_max), &
            char(9), h64(cozt(iz)% x_tables(ix)% logT_min), char(9), h64(cozt(iz)% x_tables(ix)% logT_max), &
            char(9), cozt(iz)% x_tables(ix)% ili_logRs, char(9), cozt(iz)% x_tables(ix)% ili_logTs, &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(1)% dXC), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(1)% dXO), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(1)% dXC_lookup), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(1)% dXO_lookup), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(20)% dXC), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(20)% dXO), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(20)% kap1(1)), &
            char(9), h64(cozt(iz)% x_tables(ix)% co_tables(cozt(iz)% x_tables(ix)% num_CO_tables)% kap1(4)), &
            char(9), cozt(iz)% x_tables(ix)% CO_table_numbers(2, 3), &
            char(9), cozt(iz)% x_tables(ix)% CO_table_numbers(3, 2), &
            char(9), cozt(iz)% x_tables(ix)% next_dXO_table(2), &
            char(9), cozt(iz)% x_tables(ix)% next_dXC_table(2)
      end do

      ! get_dX_lookup
      dx_vals = [0.0_dp, neg_zero_dp(), 0.01_dp, 0.1_dp, 0.5_dp, tiny(1.0_dp)]
      z_vals = [0.0_dp, 0.02_dp, 0.1_dp]
      do k = 1, size(dx_vals)
         do iz = 1, size(z_vals)
            dxl = get_dX_lookup(dx_vals(k), z_vals(iz))
            write(u, '(a,3(a,a))') 'DX_LOOKUP', char(9), h64(dx_vals(k)), char(9), h64(z_vals(iz)), char(9), h64(dxl)
         end do
      end do

      ! Do_Kap_Interpolations direct calls on gs98 (Z=0.02, X=0.70)
      zt => kap_z_tables(kap_gs98)% ar
      iz = 8; ix = 6
      rf = [0.0_dp, 0.5_dp]
      tf = [0.0_dp, 0.35_dp]
      do ir = 1, zt(iz)% x_tables(ix)% num_logRs - 1, 9
         r0 = zt(iz)% x_tables(ix)% logRs(ir)
         r1 = zt(iz)% x_tables(ix)% logRs(ir + 1)
         do jt = 1, zt(iz)% x_tables(ix)% num_logTs - 1, 20
            t0 = zt(iz)% x_tables(ix)% logTs(jt)
            t1 = zt(iz)% x_tables(ix)% logTs(jt + 1)
            do ii = 1, 2
               rr = r0 + rf(ii) * (r1 - r0)
               do jj = 1, 2
                  tt = t0 + tf(jj) * (t1 - t0)
                  call Do_Kap_Interpolations(zt(iz)% x_tables(ix)% kap1, &
                     zt(iz)% x_tables(ix)% num_logRs, zt(iz)% x_tables(ix)% num_logTs, &
                     ir, jt, r0, rr, r1, t0, tt, t1, fval, dfx, dfy)
                  write(u, '(a,4(a,i0),9(a,a))') 'DO_INTERP', char(9), iz, char(9), ix, char(9), ir, char(9), jt, &
                     char(9), h64(r0), char(9), h64(rr), char(9), h64(r1), &
                     char(9), h64(t0), char(9), h64(tt), char(9), h64(t1), &
                     char(9), h64(fval), char(9), h64(dfx), char(9), h64(dfy)
               end do
            end do
         end do
      end do
   end subroutine emit_loaders_and_interp_section

   subroutine emit_fixed_section(u, hmain)
      integer, intent(in) :: u, hmain
      type(Kap_General_Info), pointer :: p
      integer :: ie, opt, lt_opt, icx, icz, iz, ix, ip
      real(dp) :: zs(5), xs(5), rhos(3), ts(3), rho, t, lk, dlr, dlt
      real(dp) :: z, x, lr, lt
      real(dp) :: lt_zs(3), lt_xs(3), lt_lrs(3), lt_lts(3)

      call kap_ptr(hmain, p, ie)
      zs = [0.0_dp, 0.0005_dp, 0.014_dp, 0.04_dp, 0.15_dp]
      xs = [0.0_dp, 0.15_dp, 0.50_dp, 0.72_dp, 0.96_dp]
      rhos = [-10.0_dp, -3.0_dp, 6.0_dp]
      ts = [4.2_dp, 6.5_dp, 8.8_dp]

      do opt = 1, 5
         p% kap_option = opt
         do icx = 0, 1
            p% cubic_interpolation_in_X = (icx == 1)
            do icz = 0, 1
               p% cubic_interpolation_in_Z = (icz == 1)
               do iz = 1, size(zs)
                  z = zs(iz)
                  do ix = 1, size(xs)
                     x = xs(ix)
                     do ip = 1, size(rhos)
                        ! Only run full Cartesian on gn93/gs98/OP_gs98; keep others representative to keep TSV compact
                        if (opt /= kap_gn93 .and. opt /= kap_gs98 .and. opt /= kap_OP_gs98) then
                           if (iz /= 3 .or. ix /= 3 .or. ip /= 2) cycle
                        end if
                        lr = rhos(ip); lt = ts(ip)
                        rho = 10.0_dp**lr; t = 10.0_dp**lt
                        call Get1_kap_fixed_metal_Results(kap_z_tables(opt)% ar, num_kap_Zs(opt), p, &
                           z, x, rho, lr, t, lt, lk, dlr, dlt, ie)
                        if (ie /= 0) then
                           lk = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
                        end if
                        write(u, '(a,a,i0,a,a,2(a,i0),7(a,a),a,i0)') 'FIXED', char(9), 0, char(9), &
                           trim(kap_option_str(opt)), char(9), icx, char(9), icz, &
                           char(9), h64(z), char(9), h64(x), char(9), h64(lr), char(9), h64(lt), &
                           char(9), h64(lk), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
                     end do
                  end do
               end do
            end do
         end do
      end do

      ! LowT fixed sets (incl. Freedman11 & high-logR clip & OOB)
      lt_zs = [0.0005_dp, 0.02_dp, 0.15_dp]
      lt_xs = [0.0_dp, 0.35_dp, 0.72_dp]
      lt_lrs = [-10.0_dp, -6.0_dp, 2.0_dp]
      lt_lts = [3.1_dp, 3.6_dp, 2.5_dp]
      do lt_opt = 3, 6
         p% kap_lowT_option = lt_opt
         do icx = 0, 1
            p% cubic_interpolation_in_X = (icx == 1)
            do icz = 0, 1
               p% cubic_interpolation_in_Z = (icz == 1)
               if (lt_opt /= kap_lowT_fa05_gs98 .and. lt_opt /= kap_lowT_Freedman11 .and. (icx /= 1 .or. icz /= 1)) cycle
               do iz = 1, 3
                  z = lt_zs(iz)
                  x = lt_xs(iz)
                  lr = lt_lrs(iz)
                  lt = lt_lts(iz)
                  if (lt_opt == kap_lowT_Freedman11 .and. iz == 1) lt = 2.5_dp
                  rho = 10.0_dp**lr; t = 10.0_dp**lt
                  call Get1_kap_fixed_metal_Results(kap_lowT_z_tables(lt_opt)% ar, num_kap_lowT_Zs(lt_opt), p, &
                     z, x, rho, lr, t, lt, lk, dlr, dlt, ie)
                  if (ie /= 0) then
                     lk = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
                  end if
                  write(u, '(a,a,i0,a,a,2(a,i0),7(a,a),a,i0)') 'FIXED', char(9), 1, char(9), &
                     trim(kap_lowT_option_str(lt_opt)), char(9), icx, char(9), icz, &
                     char(9), h64(z), char(9), h64(x), char(9), h64(lr), char(9), h64(lt), &
                     char(9), h64(lk), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
               end do
            end do
         end do
      end do
      p% kap_option = kap_gs98
      p% kap_lowT_option = kap_lowT_fa05_gs98
      p% cubic_interpolation_in_X = .true.
      p% cubic_interpolation_in_Z = .true.
   end subroutine emit_fixed_section

   subroutine emit_co_section(u, hmain)
      integer, intent(in) :: u, hmain
      type(Kap_General_Info), pointer :: p
      integer :: ie, co_opt, icx, icz, iz, ix, id, ip
      real(dp) :: zbs(5), xs(5), dxcs(9), dxos(9), lrs(3), lts(3)
      real(dp) :: zb, x, dxc, dxo, lr, lt, rho, t, lk, dlr, dlt

      call kap_ptr(hmain, p, ie)
      zbs = [0.0_dp, 0.004_dp, 0.015_dp, 0.05_dp, 0.15_dp]
      xs = [0.0_dp, 0.03_dp, 0.25_dp, 0.70_dp, 0.90_dp]
      ! Cover (0,0), (-0,-0), neg clamp, exact subtable, dXC>dXO, dXC<dXO, midline dXC==dXO, on_diagonal, >max rescale
      dxcs = [0.0_dp, neg_zero_dp(), -0.05_dp, 0.03_dp, 0.25_dp, 0.05_dp, 0.15_dp, 0.50_dp, 0.70_dp]
      dxos = [0.0_dp, neg_zero_dp(), -0.02_dp, 0.10_dp, 0.08_dp, 0.25_dp, 0.15_dp, 0.45_dp, 0.70_dp]
      lrs = [-5.0_dp, 2.0_dp, 6.0_dp]
      lts = [5.2_dp, 6.8_dp, 8.9_dp]

      do co_opt = 1, 3
         p% kap_CO_option = co_opt
         do icx = 0, 1
            p% cubic_interpolation_in_X = (icx == 1)
            do icz = 0, 1
               p% cubic_interpolation_in_Z = (icz == 1)
               do iz = 1, size(zbs)
                  zb = zbs(iz)
                  do ix = 1, size(xs)
                     x = xs(ix)
                     do id = 1, size(dxcs)
                        dxc = dxcs(id); dxo = dxos(id)
                        if (co_opt /= kap_CO_gn93 .and. (iz /= 3 .or. ix /= 3)) cycle
                        do ip = 1, size(lrs)
                           if (co_opt == kap_CO_gn93 .and. (iz /= 3 .or. ix /= 3) .and. ip /= 1) cycle
                           lr = lrs(ip); lt = lts(ip)
                           rho = 10.0_dp**lr; t = 10.0_dp**lt
                           call Get1_kap_CO_Results(p, zb, x, dxc, dxo, rho, lr, t, lt, lk, dlr, dlt, ie)
                           if (ie /= 0) then
                              lk = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
                           end if
                           write(u, '(a,a,a,2(a,i0),9(a,a),a,i0)') 'CO', char(9), trim(kap_CO_option_str(co_opt)), &
                              char(9), icx, char(9), icz, &
                              char(9), h64(zb), char(9), h64(x), char(9), h64(dxc), char(9), h64(dxo), &
                              char(9), h64(lr), char(9), h64(lt), &
                              char(9), h64(lk), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
                        end do
                     end do
                  end do
               end do
            end do
         end do
      end do
      p% kap_CO_option = kap_CO_gs98
      p% cubic_interpolation_in_X = .true.
      p% cubic_interpolation_in_Z = .true.
   end subroutine emit_co_section

   subroutine emit_blend_hight_section(u, hmain)
      integer, intent(in) :: u, hmain
      type(Kap_General_Info), pointer :: p
      integer :: ie, it2, izbt1, ic
      real(dp) :: x, z, zb, xc, xn, xo, xne, lr, lt
      real(dp) :: flt, fht, ft2, kap, dlr, dlt

      real(dp) :: b_xs(6), b_zs(6), b_xcs(6), b_xos(6), b_lrs(6), b_lts(6)

      call kap_ptr(hmain, p, ie)
      p% kap_option = kap_gs98
      p% kap_CO_option = kap_CO_gs98
      p% kap_lowT_option = kap_lowT_fa05_gs98

      b_xs  = [0.0_dp,  0.20_dp, 0.55_dp, 0.75_dp, 0.50_dp,  0.70_dp]
      b_zs  = [0.20_dp, 0.15_dp, 0.03_dp, 0.05_dp, 0.02_dp,  0.02_dp]
      b_xcs = [0.10_dp, 0.08_dp, 0.01_dp, 0.02_dp, 0.005_dp, 0.003_dp]
      b_xos = [0.08_dp, 0.05_dp, 0.01_dp, 0.015_dp, 0.005_dp, 0.005_dp]
      b_lrs = [-3.0_dp, -4.0_dp, -5.0_dp, -4.5_dp, -10.0_dp, -45.0_dp]
      b_lts = [6.2_dp,   5.8_dp,  5.0_dp,  6.5_dp,   3.84_dp,  3.5_dp]

      do it2 = 0, 1
         p% use_Type2_opacities = (it2 == 1)
         do izbt1 = 0, 1
            p% use_Zbase_for_Type1 = (izbt1 == 1)
            p% Zbase = 0.02_dp
            p% kap_Type2_full_off_X = 0.70_dp
            p% kap_Type2_full_on_X = 0.40_dp
            p% kap_Type2_full_off_dZ = 0.001_dp
            p% kap_Type2_full_on_dZ = 0.02_dp
            do ic = 1, 6
               x   = b_xs(ic)
               z   = b_zs(ic)
               xc  = b_xcs(ic)
               xn  = 0.002_dp
               xo  = b_xos(ic)
               xne = 0.002_dp
               lr  = b_lrs(ic)
               lt  = b_lts(ic)
               call get_kap_Results_blend_T(p, x, z, xc, xn, xo, xne, lr, lt, &
                  flt, fht, ft2, kap, dlr, dlt, ie)
               if (ie /= 0) then
                  flt = 0.0_dp; fht = 0.0_dp; ft2 = 0.0_dp
                  kap = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
               end if
               write(u, '(a,2(a,i0),15(a,a),a,i0)') 'BLEND_HT', char(9), it2, char(9), izbt1, &
                  char(9), h64(p% Zbase), char(9), h64(x), char(9), h64(z), &
                  char(9), h64(xc), char(9), h64(xn), char(9), h64(xo), char(9), h64(xne), &
                  char(9), h64(lr), char(9), h64(lt), &
                  char(9), h64(flt), char(9), h64(fht), char(9), h64(ft2), &
                  char(9), h64(kap), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
            end do
         end do
      end do
   end subroutine emit_blend_hight_section

   subroutine emit_aesopus_section(u, hmain)
      integer, intent(in) :: u, hmain
      type(Kap_General_Info), pointer :: p
      integer :: ie, iz, ic
      real(dp) :: zs(5), lr, lt, x, xc, xn, xo, kap, dlr, dlt
      real(dp) :: lrs(4), lts(4), ax(4), axc(4), axn(4), axo(4)

      call kap_ptr(hmain, p, ie)
      p% kap_lowT_option = kap_lowT_AESOPUS
      aesopus_filename = 'AESOPUS_AGSS09.h5'
      call kap_aesopus_init(p, ie)
      if (ie /= 0) stop 'kap_aesopus_init failed'

      zs = [0.0_dp, 0.0005_dp, 0.0134_dp, 0.03_dp, 0.25_dp]
      lrs = [-7.5_dp, -3.0_dp, 1.0_dp, -10.0_dp]
      lts = [3.25_dp, 3.60_dp, 4.10_dp, 3.00_dp]
      ax  = [0.10_dp, 0.65_dp, 0.85_dp, 0.70_dp]
      axc = [0.001_dp, 0.015_dp, 0.0001_dp, 0.003_dp]
      axn = [0.001_dp, 0.005_dp, 0.020_dp, 0.001_dp]
      axo = [0.010_dp, 0.008_dp, 0.001_dp, 0.006_dp]

      do iz = 1, size(zs)
         do ic = 1, size(lrs)
            x  = ax(ic)
            xc = axc(ic)
            xn = axn(ic)
            xo = axo(ic)
            lr = lrs(ic); lt = lts(ic)
            call AESOPUS_get(zs(iz), x, xc, xn, xo, lr, lt, kap, dlr, dlt, ie)
            if (ie /= 0) then
               kap = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
            end if
            write(u, '(a,10(a,a),a,i0)') 'AESOPUS', &
               char(9), h64(zs(iz)), char(9), h64(x), char(9), h64(xc), char(9), h64(xn), char(9), h64(xo), &
               char(9), h64(lr), char(9), h64(lt), &
               char(9), h64(kap), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
         end do
      end do
   end subroutine emit_aesopus_section

   subroutine emit_kapcn_section(u)
      integer, intent(in) :: u
      integer :: ie, iz, ic
      real(dp) :: zs(5), xs(4), fcs(4), fns(4), lrs(4), lts(4)
      real(dp) :: kap, dlr, dlt

      call kapCN_init(.false., ie)
      if (ie /= 0) stop 'kapCN_init failed'

      zs = [0.0_dp, 0.001_dp, 0.01_dp, 0.014_dp, 0.20_dp]
      xs = [0.30_dp, 0.50_dp, 0.70_dp, 0.90_dp]
      fcs = [0.5_dp, 1.0_dp, 3.0_dp, 15.0_dp]
      fns = [0.5_dp, 1.0_dp, 2.0_dp, 6.0_dp]
      ! logRho values yielding logR = [-6.0, -3.5, -0.5] at lts(1:3), plus out-of-bounds index 4
      lrs = [-14.25_dp, -11.15_dp, -7.55_dp, 10.0_dp]
      lts = [3.25_dp, 3.45_dp, 3.65_dp, 3.90_dp]

      do iz = 1, size(zs)
         do ic = 1, size(xs)
            call kapCN_get(zs(iz), xs(ic), fcs(ic), fns(ic), lrs(ic), lts(ic), kap, dlr, dlt, ie)
            if (ie /= 0) then
               kap = 0.0_dp; dlr = 0.0_dp; dlt = 0.0_dp
            end if
            write(u, '(a,9(a,a),a,i0)') 'KAPCN', &
               char(9), h64(zs(iz)), char(9), h64(xs(ic)), char(9), h64(fcs(ic)), char(9), h64(fns(ic)), &
               char(9), h64(lrs(ic)), char(9), h64(lts(ic)), &
               char(9), h64(kap), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
         end do
      end do
   end subroutine emit_kapcn_section

   subroutine emit_cubic_interp_section(u)
      integer, intent(in) :: u
      type(interpolator) :: interp
      real(dp) :: lt_grid(4, 4), lr_grid(4, 4), f_grid(4, 4)
      real(dp) :: lt_q, lr_q, val, dt, dr, lk, dkt, dkr
      integer :: ii, jj, case_id, ie

      do case_id = 1, 4
         call interp% initialize()
         do jj = 1, 4
            do ii = 1, 4
               select case (case_id)
               case (1)
                  lt_grid(ii, jj) = 4.0_dp + 0.1_dp * dble(ii - 1)
                  lr_grid(ii, jj) = -5.0_dp + 0.3_dp * dble(jj - 1)
               case (2)
                  ! Perturbed non-Cartesian stencil matching OP master-grid layout
                  lt_grid(ii, jj) = 5.5_dp + 0.05_dp * dble(ii - 1) + 0.007_dp * dble(jj - 1)
                  lr_grid(ii, jj) = -3.2_dp + 0.25_dp * dble(jj - 1) - 0.03_dp * dble(ii - 1)
               case (3)
                  lt_grid(ii, jj) = 6.2_dp + 0.025_dp * dble(ii - 1)
                  lr_grid(ii, jj) = -1.0_dp + 0.25_dp * dble(jj - 1)
               case (4)
                  lt_grid(ii, jj) = 3.8_dp + 0.15_dp * dble(ii - 1) - 0.01_dp * dble(jj - 1)
                  lr_grid(ii, jj) = -7.0_dp + 0.4_dp * dble(jj - 1) + 0.02_dp * dble(ii - 1)
               end select
               f_grid(ii, jj) = 0.35_dp * lt_grid(ii, jj) - 0.12_dp * lr_grid(ii, jj)**2 + &
                  0.04_dp * lt_grid(ii, jj) * lr_grid(ii, jj) - 1.5_dp
               call interp% add_point(lt_grid(ii, jj), lr_grid(ii, jj), f_grid(ii, jj))
            end do
         end do
         call interp% solve_matrix()
         lt_q = lt_grid(2, 2) + 0.42_dp * (lt_grid(3, 2) - lt_grid(2, 2))
         lr_q = lr_grid(2, 2) + 0.61_dp * (lr_grid(2, 3) - lr_grid(2, 2))
         val = interp% evaluate(lt_q, lr_q)
         dt = interp% evaluate_deriv(lt_q, lr_q, .true., .false.)
         dr = interp% evaluate_deriv(lt_q, lr_q, .false., .true.)
         write(u, '(a,a,i0,5(a,a))') 'CUBIC_INT', char(9), case_id, &
            char(9), h64(lt_q), char(9), h64(lr_q), &
            char(9), h64(val), char(9), h64(dt), char(9), h64(dr)

         ie = 0
         call interpolate_kappa(case_id, lt_q, lr_q, lk, dkt, dkr, ie, lt_grid, lr_grid, f_grid)
         write(u, '(a,a,i0,5(a,a),a,i0)') 'INTERP_KAP', char(9), case_id, &
            char(9), h64(lt_q), char(9), h64(lr_q), &
            char(9), h64(lk), char(9), h64(dkt), char(9), h64(dkr), char(9), ie
      end do
   end subroutine emit_cubic_interp_section

   subroutine emit_op_params_args_section(u)
      integer, intent(in) :: u
      integer :: nptot_out, ipe_out, nrad_out, nel, ie, k, cid
      integer :: chem_ids(5), izzp(17), zs(5), as(5)
      real(dp) :: xx(5), facs(5), fap(17), fac(17), min_x
      character(len=16) :: fap_hex

      call get_op_mono_params(nptot_out, ipe_out, nrad_out)
      write(u, '(a,3(a,i0))') 'OP_PARAMS', char(9), nptot_out, char(9), ipe_out, char(9), nrad_out

      ! Use isotopes from chem_isos: neut=1 (Z=0), h1=2 (Z=1), he4=7 (Z=2), c12=12 (Z=6), fe56=103 (find via loop)
      chem_ids(1) = 2  ! h1
      chem_ids(2) = 7  ! he4
      ! locate c12, n14, fe56 from chem_isos cleanly
      chem_ids(3) = find_iso(6, 12)
      chem_ids(4) = find_iso(13, 27) ! Al27 -> maps directly to 13
      chem_ids(5) = find_iso(27, 59) ! Co59 (Z=27) -> maps down to Fe (Z=26)
      do k = 1, 5
         cid = chem_ids(k)
         zs(k) = chem_isos% Z(cid)
         as(k) = chem_isos% Z_plus_N(cid)
      end do
      xx = [0.70_dp, 0.27_dp, 0.01_dp, 0.005_dp, 0.015_dp]
      facs = [1.0_dp, 1.0_dp, 1.2_dp, 0.8_dp, 1.5_dp]
      min_x = 1.0d-4
      izzp = 0; fap = 0.0_dp; fac = 1.0_dp
      call get_op_mono_args(5, xx, min_x, chem_ids, facs, nel, izzp, fap, fac, ie)
      write(u, '(a,a,i0,a,i0,10(a,i0),5(a,a))') 'OP_ARGS', char(9), ie, char(9), nel, &
         char(9), zs(1), char(9), zs(2), char(9), zs(3), char(9), zs(4), char(9), zs(5), &
         char(9), as(1), char(9), as(2), char(9), as(3), char(9), as(4), char(9), as(5), &
         char(9), h64(fap(1)), char(9), h64(fap(2)), char(9), h64(fap(3)), char(9), h64(fap(4)), char(9), h64(fap(5))
      do k = 1, nel
         write(u, '(a,a,i0,a,i0,2(a,a))') 'OP_ARGS_EL', char(9), k, char(9), izzp(k), &
            char(9), h64(fap(k)), char(9), h64(fac(k))
      end do
   end subroutine emit_op_params_args_section

   integer function find_iso(z_want, a_want)
      integer, intent(in) :: z_want, a_want
      integer :: k
      do k = 1, num_chem_isos
         if (chem_isos% Z(k) == z_want .and. chem_isos% Z_plus_N(k) == a_want) then
            find_iso = k; return
         end if
      end do
      stop 'find_iso failed'
   end function find_iso

   subroutine emit_op_load_scalar_section(u)
      use op_load, only: FUNS, FMH, FDETA, FDF1F2, solve, BRCKR
      integer, intent(in) :: u
      integer :: i, ie
      real :: a_vals(7), w_vals(7), x_vals(7), eta_vals(7), r_sol(3), uf(0:100), sf(0:100), rion(28), uvec(4)
      real :: r, f1, f2, eta, z, uz

      a_vals = [0.0, 0.0005, 0.001, 0.005, 0.01, 0.25, 15.0]
      w_vals = [0.05, 1.5, 2.718282, 10.0, 54.59815, 100.0, 5000.0]
      x_vals = [0.01, 0.4, 0.95, 1.0, 1.8, 5.0, 40.0]
      eta_vals = [-5.0, 0.0, 1.0, 2.5, 4.0, 10.0, 50.0]

      do i = 1, 7
         r = FUNS(a_vals(i))
         write(u, '(a,2(a,a))') 'OP_FUNS', char(9), h32(a_vals(i)), char(9), h32(r)
         r = FMH(w_vals(i))
         write(u, '(a,2(a,a))') 'OP_FMH', char(9), h32(w_vals(i)), char(9), h32(r)
         ie = 0
         call FDETA(x_vals(i), eta, ie)
         if (ie /= 0) eta = 0.0
         write(u, '(a,2(a,a),a,i0)') 'OP_FDETA', char(9), h32(x_vals(i)), char(9), h32(eta), char(9), ie
         call FDF1F2(eta_vals(i), f1, f2)
         write(u, '(a,3(a,a))') 'OP_FDF1F2', char(9), h32(eta_vals(i)), char(9), h32(f1), char(9), h32(f2)
      end do

      uvec = [-4.2, -3.5, -2.7, -1.8]
      r_sol = [-3.9, -3.1, -2.1]
      do i = 1, 3
         r = r_sol(i)
         ie = 0
         call solve(uvec, r, z, uz, ie)
         write(u, '(a,3(a,a),a,i0)') 'OP_SOLVE', char(9), h32(r), char(9), h32(z), char(9), h32(uz), char(9), ie
      end do

      do i = 0, 100
         uf(i) = 0.0732 + real(i) * (20.0 - 0.0732) * 0.01
      end do
      rion = 0.0; rion(1) = 0.85; rion(2) = 0.14; rion(6) = 0.01
      ie = 0
      call BRCKR(1.0e5, 1.0e20, rion, 28, uf, 100, sf, ie)
      write(u, '(a,a,i0,4(a,a))') 'OP_BRCKR', char(9), ie, char(9), h32(sf(0)), &
         char(9), h32(sf(1)), char(9), h32(sf(50)), char(9), h32(sf(100))
   end subroutine emit_op_load_scalar_section

   subroutine init_synth_op_def(ntot)
      use op_def
      use op_load, only: IMESH
      integer, intent(in) :: ntot
      integer :: itt, jnn, k, m, n, kp2_cur, kp3_cur, ne, jh, ilab
      real :: umesh_c(nptot), semesh_c(nptot), dv_c, dv1_c
      integer :: ntotv_c
      common /mesh/ ntotv_c, dv_c, dv1_c, umesh_c, semesh_c

      real :: ratio, u_val, flne, flt_val, fz_val
      integer :: nel_op, jlo, jhi

      ite1 = 140; ite2 = 320; ite3 = 2; jne3 = 2
      ntotp = ntot
      nc = 100; nf = ntot
      ntotv_c = ntot
      ratio = 20.0 / 0.0732
      do m = 1, ntot
         u_val = real(0.0732d0 * (dble(ratio)**(dble(m - 1) / dble(ntot - 1))))
         umesh_c(m) = u_val
         semesh_c(m) = real(1.0d0 - exp(-dble(u_val)))
      end do
      dv_c = log(real(ratio)) / real(ntot - 1)
      dv1_c = dv_c

      call IMESH(umesh_c, ntot)

      if (.not. allocated(yy2)) allocate(yy2(120000))
      if (.not. allocated(nx)) allocate(nx(25000))
      if (.not. allocated(yx)) allocate(yx(25000))
      yy2 = 0.0; nx = 0; yx = 0.0
      epatom = 0.0; oplnck = 0.0; ne1p = 0; ne2p = 0
      fionp = 0.0; np = 0; kp1 = 0; kp2 = 0; kp3 = 0; npp = 0

      ! Populate a compact active block of (itt, jnn) covering JS/JE at logT=5.0..5.2 (ilab=194..214 -> itt=28..38)
      ! and general valid grid indices for test points around logT=5.0, logRho=-4.2
      do itt = 1, 91
         ilab = ite1 + 2 * (itt - 1)
         jlo = js(ilab)
         jhi = min(je(ilab), jlo + 48)
         if (mod(jlo, 2) /= 0) jlo = jlo + 1
         jn1(itt) = jlo
         jn2(itt) = jlo + 2 * 24 ! 25 density points per T
      end do
      int = 1

      ! Fill small synthetic cross sections ONLY for itt = 25..45, jnn = 1..25 (21 * 25 = 525 nodes max)
      kp2_cur = 0
      kp3_cur = 0
      do itt = 25, 45
         flt_val = 0.025 * real(ite1 + 2 * (itt - 1))
         do jnn = 1, 25
            flne = 0.25 * real(jn1(itt) + 2 * (jnn - 1))
            do n = 1, 17
               ! Realistic positive epatom monotonic in Z and T, yielding logRho spanning [-8, -1]
               epatom(n, itt, jnn) = min(real(kz(n)), 0.8 * real(kz(n)) + 0.05 * flt_val - 0.002 * flne)
               ne1p(n, itt, jnn) = max(-1, kz(n) - 3)
               ne2p(n, itt, jnn) = min(28, kz(n) - 1)
               do ne = ne1p(n, itt, jnn), ne2p(n, itt, jnn)
                  fionp(ne, n, itt, jnn) = 1.0 / real(ne2p(n, itt, jnn) - ne1p(n, itt, jnn) + 1)
               end do
               ! Reuse modular deterministic offsets inside yy2 (every (n, itt, jnn) slot distinct up to wrap? Better: 17 * 21 * 25 = 8925 slots * 13? Wait: 525*17*13 ~ 116k < 120k, even simpler: share deterministic slots mod 500 with variation per (n, itt, jnn)!)
               if (mod(itt + jnn + n, 500) >= 0) then
                  ! Put 1 unique base table per (n, itt) and shift per jnn within first 100k? Wait: 21*17*ntot = 71,400 < 120,000!
                  ! Keep kp2 distinct per (n, itt) and add jnn offset? Better: 21 * 25 * 3 elements -> only elements kz=1,2,6,26,28 active!
                  kp2(n, itt, jnn) = mod((n - 1) * 7 + (itt - 25) * 13 + (jnn - 1) * 5, 400) * 10
                  if (kp2(n, itt, jnn) + ntot > size(yy2)) kp2(n, itt, jnn) = 0
               end if
               ! Populate radacc table of 4 spline knots on umesh
               kp3(n, itt, jnn) = mod((n - 1) * 3 + (itt - 25) + (jnn - 1), 300) * 5
               npp(n, itt, jnn) = 4
            end do
         end do
      end do
      do k = 1, size(yy2)
         yy2(k) = 2.0 * (1.0 + 0.25 * sin(0.03 * real(k)) + 0.001 * real(mod(k, 250)))
      end do
      ! Set radacc knot indices/values cleanly at positions 1, 60, 130, ntot
      do k = 0, 300
         kp3_cur = k * 5
         nx(kp3_cur + 1) = 1
         nx(kp3_cur + 2) = 60
         nx(kp3_cur + 3) = 130
         nx(kp3_cur + 4) = ntot
         yx(kp3_cur + 1) = 0.5 * (1.0 + 0.01 * real(k))
         yx(kp3_cur + 2) = 1.0 * (1.0 + 0.01 * real(k))
         yx(kp3_cur + 3) = 0.75 * (1.0 + 0.01 * real(k))
         yx(kp3_cur + 4) = 0.25 * (1.0 + 0.01 * real(k))
      end do
   end subroutine init_synth_op_def

   subroutine emit_op_synth_sections(u, hmain)
      use op_def
      use op_load, only: msh
      integer, intent(in) :: u, hmain
      integer, parameter :: NTOT = 200
      real :: u_c(100), aa_c(nptot), bb_c(nptot), um_c(nptot), sem_c(nptot), dv_c, dv1_c
      integer :: in_c(nptot), itot_c, nn_c, ntotv_c
      common /cimesh/ u_c, aa_c, bb_c, in_c, itot_c, nn_c
      common /mesh/ ntotv_c, dv_c, dv1_c, um_c, sem_c

      real :: dv_o, dscat_o, uf_o(0:100)
      real, pointer :: um_p(:), sem_p(:)
      integer :: ntot_o

      call init_synth_op_def(NTOT)

      ! Emit IMESH outputs
      write(u, '(a,4(a,i0),7(a,a),2(a,i0))') 'OP_IMESH', char(9), NTOT, char(9), itot_c, char(9), nn_c, &
         char(9), in_c(NTOT), &
         char(9), h32(umin), char(9), h32(umax), &
         char(9), h32(u_c(1)), char(9), h32(u_c(50)), char(9), h32(u_c(itot_c)), &
         char(9), h32(aa_c(10)), char(9), h32(bb_c(10)), char(9), in_c(10), char(9), in_c(NTOT - 1)

      allocate(um_p(nptot), sem_p(nptot))
      call msh(dv_o, ntot_o, um_p, sem_p, uf_o, dscat_o)
      write(u, '(a,a,i0,8(a,a))') 'OP_MSH', char(9), ntot_o, &
         char(9), h32(dv_o), char(9), h32(dscat_o), &
         char(9), h32(um_p(1)), char(9), h32(um_p(ntot_o)), &
         char(9), h32(sem_p(1)), char(9), h32(sem_p(ntot_o)), &
         char(9), h32(uf_o(0)), char(9), h32(uf_o(100))
      deallocate(um_p, sem_p)

      call test_op_hu(u, hmain, NTOT)
      call test_op_osc(u, NTOT)
      call test_op_radacc(u, NTOT)
   end subroutine emit_op_synth_sections

   subroutine test_op_hu(u, hmain, ntot)
      use op_def
      use op_common, only: xindex, jrange, findne, yindex, findux, fint, fintp, scatt, screen1
      use op_ev, only: abund, rd, mix, ross, interp
      use op_eval, only: eval_op_ev
      use op_load, only: msh, screen2
      integer, intent(in) :: u, hmain, ntot
      integer :: nel, izzp(17), nkz(17), ilab(4), ih(4), jh(4), jhmin, jhmax, ie, isc, i, j, m, ntot_o
      real(dp) :: fap(17), fac(17), fltp, flrhop, g1, gx1, gy1, kap, dlr, dlt, zb
      real :: fa(17), flmu, fmu1(17), xi, flrho_s, flt_s, flne, flr(4, 4), epa, uy, eta, ux
      real :: dv_o, dscat_o, uf_o(0:100), rion(28, 4, 4), rossl(4, 4), rr(28, 17, 4, 4), g, gx, gy
      real :: fv, fpv, u4(4), p_s2(nptot), rr_s2(28)
      real, pointer :: um_p(:), sem_p(:), ff_p(:,:,:,:), rs_p(:,:,:)
      type(Kap_General_Info), pointer :: rq

      allocate(um_p(nptot), sem_p(nptot), ff_p(nptot, 17, 4, 4), rs_p(nptot, 4, 4))
      call msh(dv_o, ntot_o, um_p, sem_p, uf_o, dscat_o)

      nel = 3
      izzp(1:3) = [1, 2, 26]
      fap(1:3) = [0.85_dp, 0.14_dp, 0.01_dp]
      fac(1:3) = [1.0_dp, 1.5_dp, 0.75_dp]
      fa = 0.0; fa(1:3) = real(fap(1:3))

      u4 = [1.25, -0.5, 2.0, 4.75]
      fv = fint(u4, 0.35); fpv = fintp(u4, 0.35)
      write(u, '(a,2(a,a))') 'OP_COMMON_FINT', char(9), h32(fv), char(9), h32(fpv)

      call abund(nel, izzp, fa, flmu, fmu1, nkz)
      write(u, '(a,a,a,3(a,i0),3(a,a))') 'OP_EV_ABUND', char(9), h32(flmu), &
         char(9), nkz(1), char(9), nkz(2), char(9), nkz(3), &
         char(9), h32(fmu1(1)), char(9), h32(fmu1(2)), char(9), h32(fmu1(3))

      flt_s = 5.05
      call xindex(flt_s, ilab, xi, ih, 2, ie)
      call jrange(ih, jhmin, jhmax, 2)
      write(u, '(a,a,i0,4(a,i0),a,a,2(a,i0))') 'OP_HU_XIND', char(9), ie, &
         char(9), ih(1), char(9), ih(4), char(9), ilab(1), char(9), ilab(4), &
         char(9), h32(xi), char(9), jhmin, char(9), jhmax

      flrho_s = -4.5
      call findne(ilab, fa, nel, nkz, jhmin, jhmax, ih, flrho_s, flt_s, xi, flne, flmu, flr, epa, uy, 2, ie)
      if (ie /= 0) stop 'op_common findne failed'
      call yindex(jhmin, jhmax, flne, jh, 2, eta)
      call findux(flr, xi, eta, ux)
      write(u, '(a,6(a,a),5(a,i0))') 'OP_HU_FINDNE', char(9), h32(flne), char(9), h32(epa), &
         char(9), h32(uy), char(9), h32(eta), char(9), h32(ux), char(9), h32(flr(2, 3)), &
         char(9), jhmax, char(9), jh(1), char(9), jh(2), char(9), jh(3), char(9), jh(4)

      call rd(nel, nkz, izzp, ilab, jh, ntot, ff_p, rr, 2, um_p, fac)
      call mix(ntot, nel, fa, ff_p, rs_p, rr, rion)
      write(u, '(a,4(a,a))') 'OP_EV_RDMIX', char(9), h32(rs_p(1, 1, 1)), char(9), h32(rs_p(ntot, 4, 4)), &
         char(9), h32(rion(1, 2, 2)), char(9), h32(rion(26, 2, 2))

      ! Direct screen2 check on rs_p(:, 1, 1)
      p_s2(1:ntot) = rs_p(1:ntot, 1, 1)
      rr_s2 = rion(:, 1, 1)
      call screen2(real(exp10(2*dble(ih(1))/40d0)), real(exp10(2*dble(jh(1))/4d0)), &
         rr_s2, epa, ntot, umin, umax, um_p, p_s2)
      write(u, '(a,3(a,a))') 'OP_SCREEN2', char(9), h32(p_s2(1)), char(9), h32(p_s2(50)), char(9), h32(p_s2(ntot))

      ie = 0
      call scatt(ih, jh, rion, uf_o, rs_p, um_p, sem_p, dscat_o, ntot, epa, ie)
      if (ie /= 0) stop 'op_common scatt failed'
      write(u, '(a,2(a,a))') 'OP_COMMON_SCATT', char(9), h32(rs_p(1, 2, 2)), char(9), h32(rs_p(ntot, 3, 3))
      call screen1(ih, jh, rion, um_p, ntot, epa, rs_p)
      write(u, '(a,2(a,a))') 'OP_COMMON_SCR1', char(9), h32(rs_p(1, 2, 2)), char(9), h32(rs_p(ntot, 3, 3))

      call ross(flmu, fmu1, dv_o, ntot, rs_p, rossl)
      call interp(nel, rossl, xi, eta, g, 2, ux, uy, gx, gy)
      write(u, '(a,5(a,a))') 'OP_EV_ROSSINT', char(9), h32(rossl(1, 1)), char(9), h32(rossl(4, 4)), &
         char(9), h32(g), char(9), h32(gx), char(9), h32(gy)

      ! High-level entrypoints eval_op_ev, op_mono_get_kap, kap_get_op_mono
      call kap_ptr(hmain, rq, ie)
      do isc = 0, 1
         fltp = 5.05_dp; flrhop = -4.5_dp
         call eval_op_ev(nel, izzp(1:nel), fap(1:nel), fac(1:nel), fltp, flrhop, (isc == 1), &
            g1, gx1, gy1, um_p, sem_p, ff_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'EVAL_OP_EV', char(9), isc, &
            char(9), h64(g1), char(9), h64(gx1), char(9), h64(gy1), char(9), ie

         call op_mono_get_kap(nel, izzp(1:nel), fap(1:nel), fac(1:nel), fltp, flrhop, (isc == 1), &
            g1, gx1, gy1, um_p, sem_p, ff_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'OP_MONO_GET_KAP', char(9), isc, &
            char(9), h64(g1), char(9), h64(gx1), char(9), h64(gy1), char(9), ie

         zb = 1.2_dp
         rq% include_electron_conduction = (isc == 1)
         rq% use_blouin_conductive_opacities = .false.
         call kap_get_op_mono(hmain, zb, flrhop, fltp, .false., nel, izzp(1:nel), fap(1:nel), fac(1:nel), &
            (isc == 1), um_p, sem_p, ff_p, rs_p, kap, dlr, dlt, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'KAP_GET_OP_MONO', char(9), isc, &
            char(9), h64(kap), char(9), h64(dlr), char(9), h64(dlt), char(9), ie
      end do
      rq% include_electron_conduction = .true.
      deallocate(um_p, sem_p, ff_p, rs_p)
   end subroutine test_op_hu

   subroutine test_op_osc(u, ntot)
      use op_def
      use op_osc
      use op_eval, only: eval_alt_op
      use op_load, only: msh
      integer, intent(in) :: u, ntot
      integer :: nel, izzp(17), nkz(17), ilab(0:5), ih(0:5), jh(0:5), jhmin, jhmax, ie, isc, ntot_o
      real(dp) :: fap(17), fac(17), fltp, flrhop, g1, gx1, gy1
      real :: fa(17), flmu, xi, flrho_s, flt_s, flne, flr(4, 4), epa, uy, eta, ux
      real :: dv_o, dscat_o, uf_o(0:100), rion(28, 0:5, 0:5), rossl(0:5, 0:5), rr(28, 17, 0:5, 0:5)
      real :: fx(0:5, 0:5), fy(0:5, 0:5), fxy(0:5, 0:5), c6(6), x3(3), f3(3), d3
      real :: g, gx, gy, g2, gx2, gy2, fv, fpv, u4(4), s_out, pv1, pv2, pxv1, pxv2
      real, pointer :: um_p(:), sem_p(:), ff_p(:,:,:,:), rs_p(:,:,:)
      real :: m2(2,2), mx2(2,2), my2(2,2)
      integer :: i, j

      allocate(um_p(nptot), sem_p(nptot), ff_p(nptot, 17, 0:5, 0:5), rs_p(nptot, 0:5, 0:5))
      call msh(dv_o, ntot_o, um_p, sem_p, uf_o, dscat_o)

      nel = 3
      izzp(1:3) = [1, 2, 26]
      fap(1:3) = [0.85_dp, 0.14_dp, 0.01_dp]
      fac(1:3) = [1.0_dp, 1.5_dp, 0.75_dp]
      fa = 0.0; fa(1:3) = real(fap(1:3))

      u4 = [1.25, -0.5, 2.0, 4.75]
      fv = fint(u4, 0.35); fpv = fintp(u4, 0.35)
      f3 = [1.0, 2.5, 5.25]; x3 = [0.0, 1.0, 2.0]
      call deriv3(f3, x3, d3)
      pv1 = P1(2.3, 2.0, 3.0); pv2 = P2(2.3, 2.0, 3.0)
      pxv1 = Px1(2.3, 2.0, 3.0); pxv2 = Px2(2.3, 2.0, 3.0)
      m2 = reshape([1.0, 1.4, 2.1, 2.8], [2, 2])
      mx2 = reshape([0.3, 0.4, 0.2, 0.3], [2, 2])
      my2 = reshape([0.5, 0.6, 0.4, 0.5], [2, 2])
      call interp3(m2, mx2, my2, 0.25, 0.65, s_out)
      c6 = [0.1, 0.3, 0.7, 1.2, 1.9, 2.8]
      call GET(c6, 6)
      write(u, '(a,10(a,a))') 'OP_OSC_MATH', char(9), h32(fv), char(9), h32(fpv), char(9), h32(d3), &
         char(9), h32(pv1), char(9), h32(pv2), char(9), h32(pxv1), char(9), h32(pxv2), &
         char(9), h32(s_out), char(9), h32(c6(1)), char(9), h32(c6(6))

      call abund(nel, izzp, fa, flmu, nkz)
      flt_s = 5.05
      call xindex(flt_s, ilab, xi, ih, 2, ie)
      call jrange(ih, jhmin, jhmax, 2)
      flrho_s = -4.5
      call findne(ilab, fa, nel, nkz, jhmin, jhmax, ih, flrho_s, flt_s, xi, flne, flmu, flr, epa, uy, 2, ie)
      if (ie /= 0) stop 'op_osc findne failed'
      call yindex(jhmin, jhmax, flne, jh, 2, eta)
      call findux(flr, xi, eta, ux)
      call rd(nel, nkz, izzp, ilab, jh, ntot, ff_p, rr, 2, um_p, fac)
      call mix(ntot, nel, fa, ff_p, rs_p, rr, rion)
      call scatt(ih, jh, rion, uf_o, rs_p, um_p, sem_p, dscat_o, ntot, epa, ie)
      if (ie /= 0) stop 'op_osc scatt failed'
      call screen1(ih, jh, rion, um_p, ntot, epa, rs_p)
      call ross(flmu, dv_o, ntot, rs_p, rossl)
      call interp(nel, rossl, xi, eta, g, 2, ux, uy, gx, gy)
      call DERIV(rossl, fx, fy, fxy)
      call INTERP2(rossl, fx, fy, fxy, xi, eta, g2, gx2, gy2)
      write(u, '(a,10(a,a))') 'OP_OSC_PIPE', char(9), h32(flmu), char(9), h32(flne), char(9), h32(eta), &
         char(9), h32(ux), char(9), h32(g), char(9), h32(gx), char(9), h32(gy), &
         char(9), h32(g2), char(9), h32(gx2), char(9), h32(gy2)

      do isc = 0, 1
         fltp = 5.05_dp; flrhop = -4.5_dp
         call eval_alt_op(nel, izzp(1:nel), fap(1:nel), fac(1:nel), fltp, flrhop, (isc == 1), &
            g1, gx1, gy1, um_p, sem_p, ff_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'EVAL_ALT_OP', char(9), isc, &
            char(9), h64(g1), char(9), h64(gx1), char(9), h64(gy1), char(9), ie
         call op_mono_alt_get_kap(nel, izzp(1:nel), fap(1:nel), fac(1:nel), fltp, flrhop, (isc == 1), &
            g1, gx1, gy1, um_p, sem_p, ff_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'OP_ALT_GET_KAP', char(9), isc, &
            char(9), h64(g1), char(9), h64(gx1), char(9), h64(gy1), char(9), ie
      end do
      deallocate(um_p, sem_p, ff_p, rs_p)
   end subroutine test_op_osc

   subroutine test_op_radacc(u, ntot)
      use op_def
      use op_radacc, only: abund, rd, mix, ross, interp
      use op_eval, only: eval_op_radacc
      use op_common, only: xindex, jrange, findne, yindex, scatt, screen1
      use op_load, only: msh
      integer, intent(in) :: u, ntot
      integer :: nel, kk, izk(2), izk_pad(nrad), izzp(17), nkz(17), kzz(17), ilab(4), ih(4), jh(4), jhmin, jhmax, ie, isc, ntot_o
      real(dp) :: fap(17), fac(17), fltp, flrhop, flux, g1, grl1(2)
      real :: fa(17), flmu, fmu1(17), am1(17), xi, flrho_s, flt_s, flne, flr(4, 4), epa, uy, eta
      real :: dv_o, dscat_o, uf_o(0:100), rion(28, 4, 4), rossl(4, 4), gaml(4, 4, 17), rr(28, 17, 4, 4)
      real :: g, f_out(17)
      real, pointer :: um_p(:), sem_p(:), ff_p(:,:,:,:), ta_p(:,:,:,:), rs_p(:,:,:)

      allocate(um_p(nptot), sem_p(nptot), ff_p(nptot, 17, 4, 4), ta_p(nptot, 17, 4, 4), rs_p(nptot, 4, 4))
      call msh(dv_o, ntot_o, um_p, sem_p, uf_o, dscat_o)

      nel = 3; kk = 2
      izzp(1:3) = [1, 2, 26]
      izk(1:2) = [1, 26]
      izk_pad = 0; izk_pad(1:2) = [1, 26]
      fap(1:3) = [0.85_dp, 0.14_dp, 0.01_dp]
      fac(1:3) = [1.0_dp, 1.5_dp, 0.75_dp]
      fa = 0.0; fa(1:3) = real(fap(1:3))

      call abund(nel, izzp, kk, izk_pad, fa, kzz, flmu, am1, fmu1, nkz)
      flt_s = 5.05
      call xindex(flt_s, ilab, xi, ih, 2, ie)
      call jrange(ih, jhmin, jhmax, 2)
      flrho_s = -4.5
      call findne(ilab, fa, nel, nkz, jhmin, jhmax, ih, flrho_s, flt_s, xi, flne, flmu, flr, epa, uy, 2, ie)
      call yindex(jhmin, jhmax, flne, jh, 2, eta)

      call rd(2, kk, kzz, nel, nkz, izzp, ilab, jh, ntot, um_p, sem_p, ff_p, rr, ta_p, fac)
      call mix(kk, kzz, ntot, nel, fa, ff_p, rr, rs_p, rion)
      call scatt(ih, jh, rion, uf_o, rs_p, um_p, sem_p, dscat_o, ntot, epa, ie)
      call screen1(ih, jh, rion, um_p, ntot, epa, rs_p)
      call ross(kk, flmu, fmu1, dv_o, ntot, rs_p, rossl, gaml, ta_p)
      call interp(nel, kk, rossl, gaml, xi, eta, g, 2, f_out)
      write(u, '(a,6(a,a))') 'OP_RAD_PIPE', char(9), h32(flmu), char(9), h32(ta_p(1, 1, 1, 1)), &
         char(9), h32(g), char(9), h32(f_out(1)), char(9), h32(f_out(2)), char(9), h32(gaml(2, 2, 2))

      flux = 1.0d12
      do isc = 0, 1
         fltp = 5.05_dp; flrhop = -4.5_dp
         call eval_op_radacc(kk, izk, nel, izzp(1:nel), fap(1:nel), fac(1:nel), flux, fltp, flrhop, &
            (isc == 1), g1, grl1, um_p, sem_p, ff_p, ta_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'EVAL_OP_RAD', char(9), isc, &
            char(9), h64(g1), char(9), h64(grl1(1)), char(9), h64(grl1(2)), char(9), ie
         call op_mono_get_radacc(kk, izk, nel, izzp(1:nel), fap(1:nel), fac(1:nel), flux, fltp, flrhop, &
            (isc == 1), g1, grl1, um_p, sem_p, ff_p, ta_p, rs_p, ie)
         write(u, '(a,a,i0,3(a,a),a,i0)') 'OP_MONO_GET_RAD', char(9), isc, &
            char(9), h64(g1), char(9), h64(grl1(1)), char(9), h64(grl1(2)), char(9), ie
      end do
      deallocate(um_p, sem_p, ff_p, ta_p, rs_p)
   end subroutine test_op_radacc

end program gen_kap_r2_oracles
