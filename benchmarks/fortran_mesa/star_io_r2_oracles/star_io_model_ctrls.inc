! SPDX-License-Identifier: GPL-3.0-or-later
! Part 4 of gen_star_io_r2_oracles:
!   - write_model.f90: do_write_model (header, write1, write1_eol)
!   - read_model.f90: do_read_saved_model (read1_model, read_properties,
!     get_chem_col_names, read_prev, read_prev_properties, match_keyword,
!     match_keyword_for_string), do_read_saved_model_properties,
!     do_read_saved_model_number, do_read_saved_model_age, do_read_net_name
!   - ctrls_io.f90: check_controls, set_control, get_control,
!     set_controls_for_writing, write_controls
!   - star_job_ctrls_io.f90: check_star_job_controls, set_star_job,
!     get_star_job, set_star_job_controls_for_writing, do_write_star_job

subroutine emit_model_and_ctrls_cases(s, id, u, work_dir)
   use write_model, only: do_write_model
   use read_model, only: do_read_saved_model, do_read_saved_model_properties, &
      do_read_saved_model_number, do_read_saved_model_age, do_read_net_name
   use ctrls_io, only: check_controls, set_control, get_control, &
      set_controls_for_writing, write_controls
   use star_job_ctrls_io, only: check_star_job_controls, set_star_job, &
      get_star_job, set_star_job_controls_for_writing, do_write_star_job, &
      do_read_star_job
   use star_lib, only: alloc_star, free_star, star_setup, star_set_net
   use star_def, only: star_ptr, strlen
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   type(star_info), pointer :: s
   integer, intent(in) :: id, u
   character(len=*), intent(in) :: work_dir

   integer :: cidx, i, j, k, ierr, iou, lnum, r_id, mod_num, sp_out, nz_out, ymd_out, nret_out
   character(len=512) :: mod_path, ctrl_path, sj_path, line
   character(len=strlen) :: net_out, val_str, saved_net
   character(len=64) :: cnames(2), keybuf
   type(star_info), pointer :: sr
   real(dp) :: m_msun, iz, mla, age_out, tfac, teff_o, pnuc, ph, phe, pz, pph
   real(dp) :: ts_fac, op_fac, ccbm, xm_o, rc_o, lc_o, vc_o, cee_o, age_only

   cnames(1) = 'ms_16'
   cnames(2) = 'rot_v_16_prev'

   do cidx = 1, 2
      call setup_snapshot(s, id, cidx)
      if (cidx == 2) then
         s% generations = 2
         s% nz_old = s% nz
         call alloc_star_info_old_arrays(s, ierr)
         if (ierr /= 0) stop 'alloc_star_info_old_arrays failed'
         s% dt_next = 1.25d9
         s% dt_next_unclipped = 1.25d9
         s% mstar_old = s% mstar
         s% xh_old(:, 1:s% nz) = s% xh(:, 1:s% nz)
         s% xa_old(:, 1:s% nz) = s% xa(:, 1:s% nz)
         s% q_old(1:s% nz) = s% q(1:s% nz)
         s% dq_old(1:s% nz) = s% dq(1:s% nz)
         s% omega_old(1:s% nz) = s% omega(1:s% nz)
         s% j_rot_old(1:s% nz) = s% j_rot(1:s% nz)
      end if

      mod_path = trim(work_dir) // '/model_' // trim(cnames(cidx)) // '.mod'
      call do_write_model(id, trim(mod_path), ierr)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'write_ierr', ierr)

      ! Emit .mod file lines verbatim so Rust test can test read_mod_str & scalar readers
      open(newunit=iou, file=trim(mod_path), status='old', action='read', iostat=ierr)
      lnum = 0
      do
         read(iou, '(A)', iostat=ierr) line
         if (ierr /= 0) exit
         lnum = lnum + 1
         write(keybuf, '("line:",I0)') lnum
         call emit_str(u, 'mod_io', trim(cnames(cidx)), 'modline', trim(keybuf), trim(line))
      end do
      close(iou)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'modline', 'nlines', lnum)

      ! Test do_read_saved_model_properties, do_read_saved_model_number, do_read_saved_model_age
      net_out = ''
      sp_out = 0; nz_out = 0; ymd_out = 0; mod_num = -1; nret_out = 0
      m_msun = 0.0_dp; iz = 0.0_dp; mla = 0.0_dp; age_out = 0.0_dp; tfac = 0.0_dp
      teff_o = 0.0_dp; pnuc = 0.0_dp; ph = 0.0_dp; phe = 0.0_dp; pz = 0.0_dp; pph = 0.0_dp
      ts_fac = 0.0_dp; op_fac = 0.0_dp; ccbm = 0.0_dp; xm_o = 0.0_dp
      rc_o = 0.0_dp; lc_o = 0.0_dp; vc_o = 0.0_dp; cee_o = 0.0_dp
      call do_read_saved_model_properties(trim(mod_path), &
         net_out, sp_out, nz_out, ymd_out, &
         m_msun, iz, mla, mod_num, age_out, tfac, teff_o, &
         pnuc, ph, phe, pz, pph, ts_fac, op_fac, ccbm, &
         xm_o, rc_o, lc_o, vc_o, cee_o, nret_out, ierr)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_ierr', ierr)
      call emit_str(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_net_name', trim(net_out))
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_species', sp_out)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_n_shells', nz_out)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_model_number', mod_num)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_num_retries', nret_out)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_m_div_msun', m_msun)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_initial_z', iz)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_mixing_length_alpha', mla)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_star_age', age_out)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_tau_factor', tfac)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_Teff', teff_o)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_xmstar', xm_o)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_R_center', rc_o)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_L_center', lc_o)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_v_center', vc_o)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'props_cumulative_energy_error', cee_o)

      mod_num = -1
      call do_read_saved_model_number(trim(mod_path), mod_num, ierr)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_mod_num', mod_num)
      age_only = -1.0_dp
      call do_read_saved_model_age(trim(mod_path), age_only, ierr)
      call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_mod_age', age_only)

      open(newunit=iou, file=trim(mod_path), status='old', action='read', iostat=ierr)
      read(iou, *, iostat=ierr)
      read(iou, *, iostat=ierr)
      read(iou, *, iostat=ierr)
      read(iou, *, iostat=ierr)
      saved_net = ''
      call do_read_net_name(iou, saved_net, ierr)
      close(iou)
      call emit_str(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_net_name', trim(saved_net))

      ! Test do_read_saved_model on a fresh star instance
      call alloc_star(r_id, ierr)
      call star_ptr(r_id, sr, ierr)
      call set_default_star_job_controls()
      call store_star_job_controls(sr, ierr)
      sr% job% mesa_dir = s% job% mesa_dir
      sr% job% warn_run_star_extras = .false.
      sr% inlist_fname = ''
      call star_setup(r_id, '', ierr)
      call do_read_saved_model(sr, trim(mod_path), ierr)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_saved_ierr', ierr)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_nz', sr% nz)
      call emit_int(u, 'mod_io', trim(cnames(cidx)), 'out', 'read_species', sr% species)
      do k = 1, sr% nz
         write(keybuf, '("rd_lnd:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xh(sr% i_lnd, k))
         write(keybuf, '("rd_lnT:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xh(sr% i_lnT, k))
         write(keybuf, '("rd_lnR:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xh(sr% i_lnR, k))
         write(keybuf, '("rd_L:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xh(sr% i_lum, k))
         write(keybuf, '("rd_dq:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% dq(k))
         write(keybuf, '("rd_xa1:",I0)') k
         call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xa(1, k))
         if (sr% v_flag) then
            write(keybuf, '("rd_v:",I0)') k
            call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% xh(sr% i_v, k))
         end if
         if (sr% rotation_flag) then
            write(keybuf, '("rd_omega:",I0)') k
            call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% omega(k))
            write(keybuf, '("rd_jrot:",I0)') k
            call emit_real(u, 'mod_io', trim(cnames(cidx)), 'out', trim(keybuf), sr% j_rot(k))
         end if
      end do
      call free_star(r_id, ierr)
   end do

   ! Controls IO: check_controls, set_control, get_control, set_controls_for_writing, write_controls
   call setup_snapshot(s, id, 1)

   s% energy_eqn_option = 'dedt'
   call check_controls(s, ierr)
   call emit_int(u, 'ctrls_io', 'check_dedt', 'out', 'ierr', ierr)
   s% energy_eqn_option = 'eps_grav'
   call check_controls(s, ierr)
   call emit_int(u, 'ctrls_io', 'check_eps_grav', 'out', 'ierr', ierr)
   s% energy_eqn_option = 'bogus'
   call check_controls(s, ierr)
   call emit_int(u, 'ctrls_io', 'check_bogus', 'out', 'ierr', ierr)
   s% energy_eqn_option = 'dedt'

   call set_control(s, 'initial_mass', '2.25d0', ierr)
   call emit_real(u, 'ctrls_io', 'set_initial_mass', 'out', 'val', s% initial_mass)
   call get_control(s, 'initial_mass', val_str, ierr)
   call emit_int(u, 'ctrls_io', 'get_initial_mass', 'out', 'ierr', ierr)
   call emit_str(u, 'ctrls_io', 'get_initial_mass', 'out', 'str', trim(adjustl(val_str)))

   call set_control(s, 'mixing_length_alpha', '1.875d0', ierr)
   call emit_real(u, 'ctrls_io', 'set_alpha_mlt', 'out', 'val', s% mixing_length_alpha)

   call set_control(s, 'x_ctrl(4)', '3.5d0', ierr)
   call emit_real(u, 'ctrls_io', 'set_x_ctrl_4', 'out', 'val', s% x_ctrl(4))

   call set_control(s, 'overshoot_f(2)', '0.016d0', ierr)
   call emit_real(u, 'ctrls_io', 'set_overshoot_f_2', 'out', 'val', s% overshoot_f(2))

   call set_control(s, 'MLT_option', '''Henyey''', ierr)
   call emit_str(u, 'ctrls_io', 'set_mlt_option', 'out', 'val', trim(s% MLT_option))
   call get_control(s, 'MLT_option', val_str, ierr)
   call emit_str(u, 'ctrls_io', 'get_mlt_option', 'out', 'str', trim(adjustl(val_str)))

   call set_control(s, 'max_model_number', '250', ierr)
   call emit_int(u, 'ctrls_io', 'set_max_model_number', 'out', 'val', s% max_model_number)

   call set_control(s, 'use_ledoux_criterion', '.true.', ierr)
   call emit_bool(u, 'ctrls_io', 'set_ledoux', 'out', 'val', s% use_ledoux_criterion)
   call get_control(s, 'use_ledoux_criterion', val_str, ierr)
   call emit_str(u, 'ctrls_io', 'get_ledoux', 'out', 'str', trim(adjustl(val_str)))

   ! Suffix collision test matching upstream ctrls_io.f90:4233
   call get_control(s, 'max_timestep', val_str, ierr)
   call emit_int(u, 'ctrls_io', 'get_max_timestep_collision', 'out', 'ierr', ierr)
   call emit_str(u, 'ctrls_io', 'get_max_timestep_collision', 'out', 'str', trim(adjustl(val_str)))

   call get_control(s, 'no_such_control', val_str, ierr)
   call emit_int(u, 'ctrls_io', 'get_missing', 'out', 'ierr', ierr)

   ctrl_path = trim(work_dir) // '/written_controls.nml'
   call write_controls(s, trim(ctrl_path), ierr)
   call emit_int(u, 'ctrls_io', 'write_controls', 'out', 'ierr', ierr)

   ! Star Job Controls IO: check_star_job_controls, set_star_job, get_star_job,
   ! set_star_job_controls_for_writing, do_write_star_job
   s% job% write_profile_when_terminate = .false.
   s% job% save_model_when_terminate = .false.
   call check_star_job_controls(s, ierr)
   call emit_int(u, 'star_job_io', 'check_ok', 'out', 'ierr', ierr)

   s% job% write_profile_when_terminate = .true.
   s% job% filename_for_profile_when_terminate = ''
   call check_star_job_controls(s, ierr)
   call emit_int(u, 'star_job_io', 'check_missing_prof_fname', 'out', 'ierr', ierr)
   s% job% write_profile_when_terminate = .false.

   s% job% save_model_when_terminate = .true.
   s% job% save_model_filename = ''
   call check_star_job_controls(s, ierr)
   call emit_int(u, 'star_job_io', 'check_missing_mod_fname', 'out', 'ierr', ierr)
   s% job% save_model_when_terminate = .false.

   call set_star_job(s, 'create_pre_main_sequence_model', '.true.', ierr)
   call emit_bool(u, 'star_job_io', 'set_pre_ms', 'out', 'val', s% job% create_pre_main_sequence_model)
   call get_star_job(s, 'create_pre_main_sequence_model', val_str, ierr)
   call emit_str(u, 'star_job_io', 'get_pre_ms', 'out', 'str', trim(adjustl(val_str)))

   call set_star_job(s, 'new_net_name', '''pp_cno_extras.net''', ierr)
   call emit_str(u, 'star_job_io', 'set_new_net_name', 'out', 'val', trim(s% job% new_net_name))
   call get_star_job(s, 'new_net_name', val_str, ierr)
   call emit_str(u, 'star_job_io', 'get_new_net_name', 'out', 'str', trim(adjustl(val_str)))

   call set_star_job(s, 'special_rate_factor(3)', '2.5d0', ierr)
   call emit_real(u, 'star_job_io', 'set_special_rate_3', 'out', 'val', s% job% special_rate_factor(3))

   call set_star_job(s, 'change_RSP2_flag', '.true.', ierr)
   call emit_bool(u, 'star_job_io', 'set_change_rsp2', 'out', 'val', s% job% change_RSP2_flag)

   ! Suffix collision test matching upstream star_job_ctrls_io.f90:1721
   call get_star_job(s, 'initial_age', val_str, ierr)
   call emit_int(u, 'star_job_io', 'get_initial_age_collision', 'out', 'ierr', ierr)
   call emit_str(u, 'star_job_io', 'get_initial_age_collision', 'out', 'str', trim(adjustl(val_str)))

   call get_star_job(s, 'no_such_key', val_str, ierr)
   call emit_int(u, 'star_job_io', 'get_missing', 'out', 'ierr', ierr)

   sj_path = trim(work_dir) // '/written_star_job.nml'
   call do_write_star_job(s, trim(sj_path), ierr)
   call emit_int(u, 'star_job_io', 'do_write_star_job', 'out', 'ierr', ierr)

   ctrl_path = trim(work_dir) // '/extra_sj.inlist'
   open(newunit=iou, file=trim(ctrl_path), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') '&star_job'
   write(iou, '(A)') "  new_net_name = 'approx21.net'"
   write(iou, '(A)') '  initial_zfracs = 3'
   write(iou, '(A)') '/'
   close(iou)

   mod_path = trim(work_dir) // '/read_sj.inlist'
   open(newunit=iou, file=trim(mod_path), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') '&star_job'
   write(iou, '(A)') '  change_net = .true.'
   write(iou, '(A)') '  read_extra_star_job_inlist(1) = .true.'
   write(iou, '(A)') "  extra_star_job_inlist_name(1) = '" // trim(ctrl_path) // "'"
   write(iou, '(A)') '/'
   close(iou)

   s% job% warn_run_star_extras = .false.
   call do_read_star_job(s, trim(mod_path), ierr)
   call emit_int(u, 'star_job_io', 'do_read_star_job', 'out', 'ierr', ierr)
   call emit_bool(u, 'star_job_io', 'do_read_star_job', 'out', 'change_net', s% job% change_net)
   call emit_str(u, 'star_job_io', 'do_read_star_job', 'out', 'new_net_name', trim(s% job% new_net_name))
   call emit_int(u, 'star_job_io', 'do_read_star_job', 'out', 'initial_zfracs', s% job% initial_zfracs)
end subroutine emit_model_and_ctrls_cases
