! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 hex + decimal reference vectors against compiled MESA 26.4.1
! (`libstar.a` + `CRMATH`) for `star__init` Round-2 parity (#1590).

program gen_star_init_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp, qp, msun, secyer, rsun, lsun, pi, standard_cgrav, ln10
   use math_lib, only: MATH_BACKEND, math_init
   use chem_def, only: chem_isos, ih1, ihe3, ihe4, ic12, io16, isi28, ico56, ini56
   use star_def, only: star_info, star_ptr
   use star_lib, only: alloc_star, free_star, starlib_init, &
      star_set_kap_and_eos_handles, star_set_colors_handles, star_setup, &
      star_load_zams, star_write_model, star_set_uniform_omega, &
      star_create_initial_model, star_create_pre_ms_model
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use other_extras, only: null_extras_startup, null_extras_check_model, &
      null_extras_start_step, null_extras_finish_step, null_extras_after_evolve, &
      null_how_many_extra_history_columns, null_data_for_extra_history_columns, &
      null_how_many_extra_profile_columns, null_data_for_extra_profile_columns
   use ctrls_io, only: set_default_controls, store_controls
   use hydro_vars, only: set_vars
   use mass_utils, only: non_rect_array, accurate_mass_difference, reconstruct_m, &
      reconstruct_xm, make_compressed_intersect, prepare_pass_fraction, &
      compute_pass_fraction, find_j_ranges, integrate_conserved
   use eps_mdot, only: calculate_eps_mdot
   use adjust_mass, only: do_adjust_mass
   use mesh_functions, only: max_allowed_gvals, num_mesh_functions, set_mesh_function_data
   use adjust_mesh_support, only: get_gval_info, check_validity
   use mesh_plan, only: do_mesh_plan
   use adjust_mesh, only: remesh
   use mesh_adjust, only: do_mesh_adjust, do_prune_mesh_surface, set_lnT_for_energy_with_tol
   use adjust_mesh_split_merge, only: remesh_split_merge
   use create_initial_model, only: build_initial_model
   use pre_ms_model, only: build_pre_ms_model
   use init_model, only: get_zams_model
   use init, only: load_saved_model, create_initial_model, create_pre_ms_model, load_zams_model
   use adjust_xyz, only: change_net, change_small_net, get_xa_for_standard_metals, &
      get_xa_for_accretion, set_z, set_y, set_uniform_composition, set_standard_composition, &
      set_uniform_xa_from_file, set_composition, do_change_to_xa_for_accretion, &
      set_abundance_ratio, do_replace, do_set_abundance, do_uniform_mix_section, &
      do_uniform_mix_envelope_down_to_t
   use adjust_net, only: check_adjust_net
   use remove_shells, only: do_remove_center_at_cell_k, do_remove_center_by_temperature, &
      do_remove_center_by_radius_cm, do_remove_inner_fraction_q, do_remove_center_by_he4, &
      do_remove_center_by_c12_o16, do_remove_center_by_si28, do_remove_center_to_reduce_co56_ni56, &
      do_remove_center_by_ye, do_remove_center_by_entropy, do_remove_center_by_infall_kms, &
      do_remove_center_at_inner_max_abs_v, do_remove_center_by_mass_gm, do_remove_fe_core, &
      do_zero_inner_v_by_mass_gm, do_relax_to_star_cut, do_remove_surface_by_v_surf_km_s, &
      do_remove_surface_by_v_surf_div_cs, do_remove_surface_by_v_surf_div_v_escape, &
      do_remove_surface_at_cell_k, do_remove_surface_at_he_core_boundary, &
      do_remove_surface_by_optical_depth, do_remove_surface_by_density, &
      do_remove_surface_by_pressure, do_remove_surface_by_radius_cm, do_remove_surface_by_q, &
      do_remove_surface_by_mass_gm, do_limit_center_logp, do_remove_center_by_logrho, &
      do_remove_fallback
   use set_flags, only: set_v_flag, set_u_flag, set_RTI_flag, set_RSP2_flag, set_RSP_flag, &
      set_w_div_wc_flag, set_j_rot_flag, set_D_omega_flag, set_am_nu_rot_flag, set_rotation_flag
   use relax, only: do_relax_z, do_relax_mass, do_relax_to_limit, do_relax_mass_scale, &
      do_relax_num_steps, do_relax_to_radiative_core, do_relax_composition, &
      do_relax_angular_momentum, do_relax_entropy, do_relax_core, do_relax_m_center, &
      do_relax_r_center, do_relax_v_center, do_relax_l_center, do_relax_dxdt_nuc_factor, &
      do_relax_eps_nuc_factor, do_relax_opacity_max, do_relax_max_surf_dq, &
      do_relax_to_xaccrete, do_relax_y, do_relax_tau_factor, do_relax_opacity_factor, &
      do_relax_tsurf_factor, do_relax_uniform_omega, do_relax_irradiation, do_relax_mass_change
   use run_star_support, only: before_step_loop, after_step_loop, &
      do_star_job_controls_before, do_star_job_controls_after, &
      resolve_inlist_fname, do_evolve_one_step, terminate_normal_evolve_loop
   implicit none

   character(len=512) :: mdir_env, out_path, run_dir, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u

   call get_environment_variable('MESA_DIR', mdir_env)
   if (len_trim(mdir_env) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'

   if (command_argument_count() >= 2) then
      call get_command_argument(1, out_path)
      call get_command_argument(2, run_dir)
   else
      stop 'usage: gen_star_init_r2_oracles <out_tsv> <scratch_run_dir>'
   end if

   call math_init()
   call read_ver(mdir_env, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# SPYRES MESA 26.4.1 star__init Round-2 oracle vectors (#1590)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))

   call emit_mass_utils_eps_cases(u, mdir_env, run_dir)
   call emit_mesh_cases(u, mdir_env, run_dir)
   call emit_init_models_cases(u, mdir_env, run_dir)
   call emit_adjust_xyz_net_cases(u, mdir_env, run_dir)
   call emit_remove_shells_cases(u, mdir_env, run_dir)
   call emit_set_flags_cases(u, mdir_env, run_dir)
   call emit_relax_support_cases(u, mdir_env, run_dir)

   close(u)

contains

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: vu, ios
      ver = 'unknown'
      open(newunit=vu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=ios)
      if (ios == 0) then
         read(vu, '(A)', iostat=ios) ver
         close(vu)
      end if
      ver = adjustl(ver)
   end subroutine read_ver

   pure function to_hex(val) result(hbuf)
      real(dp), intent(in) :: val
      character(len=16) :: hbuf
      integer(int64) :: bits
      bits = transfer(val, 0_int64)
      write(hbuf, '(Z16.16)') bits
   end function to_hex

   pure function to_hex_qp(val) result(hbuf)
      real(qp), intent(in) :: val
      character(len=32) :: hbuf
      integer(int64) :: words(2)
      words = transfer(val, [0_int64, 0_int64])
      write(hbuf, '(Z16.16,Z16.16)') words(2), words(1)
   end function to_hex_qp

   pure real(dp) function from_hex(hstr)
      character(len=*), intent(in) :: hstr
      integer(int64) :: bits
      read(hstr, '(Z16)') bits
      from_hex = transfer(bits, 0.0_dp)
   end function from_hex

   subroutine init_zams_star(mdir, rdir, mass_msun, s, id, ierr)
      character(len=*), intent(in) :: mdir, rdir
      real(dp), intent(in) :: mass_msun
      type(star_info), pointer, intent(out) :: s
      integer, intent(out) :: id, ierr
      integer :: iu
      character(len=512) :: empty_inlist

      empty_inlist = trim(rdir) // '/empty_inlist'
      open(newunit=iu, file=trim(empty_inlist), status='replace', action='write', iostat=ierr)
      if (ierr /= 0) stop 'failed to write empty_inlist'
      write(iu, '(A)') '&star_job'
      write(iu, '(A)') '/'
      write(iu, '(A)') '&controls'
      write(iu, '(A)') '/'
      close(iu)

      ierr = 0
      call alloc_star(id, ierr)
      if (ierr /= 0) stop 'alloc_star failed'
      call star_ptr(id, s, ierr)
      if (ierr /= 0) stop 'star_ptr failed'
      call set_default_star_job_controls()
      call store_star_job_controls(s, ierr)
      if (ierr /= 0) stop 'store_star_job_controls failed'

      s% job% mesa_dir = trim(mdir)
      s% inlist_fname = trim(empty_inlist)
      call starlib_init(s, ierr)
      if (ierr /= 0) stop 'starlib_init failed'
      call star_set_kap_and_eos_handles(id, ierr)
      if (ierr /= 0) stop 'star_set_kap_and_eos_handles failed'
      call star_set_colors_handles(id, ierr)
      if (ierr /= 0) stop 'star_set_colors_handles failed'
      call star_setup(id, s% inlist_fname, ierr)
      if (ierr /= 0) stop 'star_setup failed'

      s% initial_mass = mass_msun
      s% initial_z = 0.02_dp
      s% kap_rq% Zbase = 0.02_dp
      s% okay_to_remesh = .false.
      s% do_history_file = .false.
      s% report_ierr = .true.
      s% extras_startup => null_extras_startup
      s% extras_check_model => null_extras_check_model
      s% extras_start_step => null_extras_start_step
      s% extras_finish_step => null_extras_finish_step
      s% extras_after_evolve => null_extras_after_evolve
      s% how_many_extra_history_columns => null_how_many_extra_history_columns
      s% data_for_extra_history_columns => null_data_for_extra_history_columns
      s% how_many_extra_profile_columns => null_how_many_extra_profile_columns
      s% data_for_extra_profile_columns => null_data_for_extra_profile_columns
      s% job% warn_run_star_extras = .false.
      s% job% pgstar_flag = .false.
      call star_load_zams(id, ierr)
      if (ierr /= 0) stop 'star_load_zams failed'
      s% dt = 1.0e7_dp
      s% okay_to_set_mixing_info = .true.
      call set_vars(s, s% dt, ierr)
      if (ierr /= 0) stop 'set_vars failed'
   end subroutine init_zams_star

   include 'mass_utils_eps_cases.inc'
   include 'mesh_cases.inc'
   include 'init_models_cases.inc'
   include 'adjust_xyz_net_cases.inc'
   include 'remove_shells_cases.inc'
   include 'set_flags_cases.inc'
   include 'relax_support_cases.inc'

end program gen_star_init_r2_oracles
