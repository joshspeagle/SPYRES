! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 IEEE-754 hex (Z16.16) oracle vectors for `astero` (#1571)
! by linking directly against compiled libastero.a, libadipls.a, libstar.a,
! libstar_data.a, libgyre_mesa.a, libgyre.a, and MESA base modules.
module astero_r2_mocks
   use const_def, only: dp, strlen
   use star_def, only: maxlen_history_column_name, maxlen_profile_column_name
   implicit none
contains
   subroutine mock_extras_controls(id_in, ierr_out)
      integer, intent(in) :: id_in
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_extras_controls

   subroutine mock_extras_startup(id_in, restart_in, ierr_out)
      integer, intent(in) :: id_in
      logical, intent(in) :: restart_in
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_extras_startup

   integer function mock_extras_finish_step(id_in)
      integer, intent(in) :: id_in
      mock_extras_finish_step = 0
   end function mock_extras_finish_step

   subroutine mock_extras_after_evolve(id_in, ierr_out)
      integer, intent(in) :: id_in
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_extras_after_evolve

   integer function mock_hm_hist(id_in)
      integer, intent(in) :: id_in
      mock_hm_hist = 0
   end function mock_hm_hist

   subroutine mock_data_hist(id_in, n_in, names_out, vals_out, ierr_out)
      integer, intent(in) :: id_in, n_in
      character(len=maxlen_history_column_name) :: names_out(n_in)
      real(dp) :: vals_out(n_in)
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_data_hist

   integer function mock_hm_prof(id_in)
      integer, intent(in) :: id_in
      mock_hm_prof = 0
   end function mock_hm_prof

   subroutine mock_data_prof(id_in, n_in, nz_in, names_out, vals_out, ierr_out)
      integer, intent(in) :: id_in, n_in, nz_in
      character(len=maxlen_profile_column_name) :: names_out(n_in)
      real(dp) :: vals_out(nz_in, n_in)
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_data_prof

   subroutine mock_set_param(id_in, name_in, val_in, ierr_out)
      integer, intent(in) :: id_in
      character(len=strlen), intent(in) :: name_in
      real(dp), intent(in) :: val_in
      integer, intent(out) :: ierr_out
      ierr_out = 0
   end subroutine mock_set_param

   subroutine mock_set_constraint(id_in, name_in, val_out, ierr_out)
      integer, intent(in) :: id_in
      character(len=strlen), intent(in) :: name_in
      real(dp), intent(out) :: val_out
      integer, intent(out) :: ierr_out
      val_out = 0d0
      ierr_out = 0
   end subroutine mock_set_constraint
end module astero_r2_mocks

program gen_astero_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp, strlen, pi, pi4, msun, rsun, lsun, standard_cgrav
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND
   use auto_diff_support, only: auto_diff_real_2var_order1
   use astero_r2_mocks
   use star_def, only: star_info, star_ptr, maxlen_history_column_name
   use star_lib, only: alloc_star, free_star
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use astero_def
   use astero_lib
   use astero_support
   use adipls_support
   use extras_support
   use astero_run_support, only: bobyqa_param, simplex_param, simplex_inverse, &
      set_sample_averages, zero_best_info

   implicit none

   character(len=512) :: mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver, fflags_str, orig_cwd
   character(len=512) :: amdl_210_path
   integer :: ierr, u, id, rc, status
   type(star_info), pointer :: s

   ! Common blocks shared with ADIPLS / set_adipls_controls
   common/cadr_param/ &
      para_el, para_els1, para_dels, para_dfsig1, para_dfsig2, &
      para_sig1, para_sig2, para_dfsig, para_eltrw1, para_eltrw2, &
      para_sgtrw1, para_sgtrw2
   real(dp) :: &
      para_el, para_els1, para_dels, para_dfsig1, para_dfsig2, &
      para_sig1, para_sig2, para_dfsig, para_eltrw1, para_eltrw2, &
      para_sgtrw1, para_sgtrw2

   common/cadi_param/ &
      ipara_nsel, ipara_nsig1, ipara_nsig2, ipara_itrsig, ipara_nsig, &
      ipara_istsig, ipara_inomd1, ipara_iscan
   integer :: &
      ipara_nsel, ipara_nsig1, ipara_nsig2, ipara_itrsig, ipara_nsig, &
      ipara_istsig, ipara_inomd1, ipara_iscan

   common/coutpt/ &
      ipara_nout, ipara_nprcen, ipara_iper, ipara_irotkr, ipara_nprtkr, &
      ipara_igm1kr, ipara_npgmkr, ipara_nfmode, ipara_nfmesh, ipara_ispcpr, &
      ipara_npout, ipara_nobs_stmx, ipara_nfmscn
   integer :: &
      ipara_nout, ipara_nprcen, ipara_iper, ipara_irotkr, ipara_nprtkr, &
      ipara_igm1kr, ipara_npgmkr, ipara_nfmode, ipara_nfmesh, ipara_ispcpr, &
      ipara_npout, ipara_nobs_stmx, ipara_nfmscn

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   call get_environment_variable('ORACLE_SCRATCH_DIR', scratch_dir)
   if (len_trim(scratch_dir) == 0) scratch_dir = 'build/scratch'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_astero_r2_oracles.tsv'
   end if

   call getcwd(orig_cwd)
   amdl_210_path = trim(orig_cwd) // '/data/fast_scan_grid__call_000210.amdl.tsv'

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call alloc_star(id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   call set_default_controls()
   call store_controls(s, ierr)
   if (ierr /= 0) stop 'store_controls failed'
   s%job%mesa_dir = trim(mesa_dir)
   s%inlist_fname = ''
   s%use_other_astero_freq_corr = .false.

   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 astero R2 oracle vectors (#1571)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   call chdir(trim(scratch_dir), status)
   if (status /= 0) stop 'chdir scratch_dir failed'

   rc = 0
   call emit_control_and_sequence_cases()
   call emit_ratio_and_interp_cases()
   call emit_obs_and_surface_corr_cases()
   call emit_chi2_cases()
   call emit_adipls_and_mode_scan_cases()
   call emit_def_extras_run_support_cases()

   call chdir(trim(orig_cwd), status)
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' astero oracle rows.'
   call free_star(id, ierr)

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

   real(dp) function hexd(bits)
      integer(int64), intent(in) :: bits
      hexd = transfer(bits, 0d0)
   end function hexd

   real(dp) function nan_q()
      nan_q = hexd(int(Z'7FF8000000000000', int64))
   end function nan_q

   real(dp) function pos_inf()
      pos_inf = hexd(int(Z'7FF0000000000000', int64))
   end function pos_inf

   subroutine emit_f64(cid, role, field, part, val)
      character(len=*), intent(in) :: cid, role, field, part
      real(dp), intent(in) :: val
      character(len=16) :: hex_buf
      character(len=32) :: dec_buf
      integer(int64) :: bits
      bits = transfer(val, 0_int64)
      write(hex_buf, '(Z16.16)') bits
      write(dec_buf, '(ES24.16E3)') val
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // &
         trim(field) // char(9) // trim(part) // char(9) // hex_buf // char(9) // trim(adjustl(dec_buf))
      rc = rc + 1
   end subroutine emit_f64

   subroutine emit_i32(cid, role, field, part, ival)
      character(len=*), intent(in) :: cid, role, field, part
      integer, intent(in) :: ival
      character(len=16) :: hex_buf
      character(len=32) :: dec_buf
      integer(int64) :: i64
      i64 = int(ival, int64)
      write(hex_buf, '(Z16.16)') i64
      write(dec_buf, '(I0)') ival
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // &
         trim(field) // char(9) // trim(part) // char(9) // hex_buf // char(9) // trim(adjustl(dec_buf))
      rc = rc + 1
   end subroutine emit_i32

   subroutine emit_bool(cid, role, field, part, bval)
      character(len=*), intent(in) :: cid, role, field, part
      logical, intent(in) :: bval
      character(len=16) :: hex_buf
      character(len=8) :: dec_buf
      if (bval) then
         hex_buf = '0000000000000001'
         dec_buf = 'T'
      else
         hex_buf = '0000000000000000'
         dec_buf = 'F'
      end if
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // &
         trim(field) // char(9) // trim(part) // char(9) // hex_buf // char(9) // trim(dec_buf)
      rc = rc + 1
   end subroutine emit_bool

   subroutine reset_astero_state()
      integer :: i
      call init_astero_def()
      call init_sample_ptrs()
      nl(:) = 0
      freq_target(:,:) = 0d0
      freq_sigma(:,:) = 0d0
      model_freq(:,:) = 0d0
      model_freq_corr(:,:) = 0d0
      model_inertia(:,:) = 0d0
      model_order(:,:) = 0
      model_freq_alt_up(:,:) = 0d0
      model_freq_corr_alt_up(:,:) = 0d0
      model_inertia_alt_up(:,:) = 0d0
      model_order_alt_up(:,:) = 0
      model_freq_alt_down(:,:) = 0d0
      model_freq_corr_alt_down(:,:) = 0d0
      model_inertia_alt_down(:,:) = 0d0
      model_order_alt_down(:,:) = 0
      i2_for_r02(:) = 0
      ratios_n = 0
      ratios_l0_first = 0
      ratios_l1_first = 0
      ratios_r01(:) = 0d0
      ratios_r10(:) = 0d0
      sigmas_r01(:) = 0d0
      sigmas_r10(:) = 0d0
      ratios_r02(:) = 0d0
      sigmas_r02(:) = 0d0
      model_ratios_n = 0
      model_ratios_l0_first = 0
      model_ratios_l1_first = 0
      model_ratios_r01(:) = 0d0
      model_ratios_r10(:) = 0d0
      model_ratios_r02(:) = 0d0
      l0_n_obs(:) = 0
      delta_nu = -1d0
      delta_nu_sigma = -1d0
      delta_nu_model = -1d0
      nu_max = -1d0
      nu_max_sigma = -1d0
      nu_max_model = -1d0
      nu_max_sun = 3090d0
      delta_nu_sun = 135.1d0
      avg_nu_obs = 0d0
      avg_radial_n = 0d0
      avg_nu_model = 0d0
      correction_scheme = 'none'
      correction_b = 4.9d0
      correction_factor = 0d0
      correction_r = 1d0
      correction_a = 0d0
      a_div_r = 0d0
      a1 = 0d0
      a3 = 0d0
      power_law_a = 0d0
      power_law_b = 0d0
      sonoi_a = 0d0
      sonoi_b = 0d0
      surf_coef1 = 0d0
      surf_coef2 = 0d0
      save_next_best_at_higher_frequency = .false.
      save_next_best_at_lower_frequency = .false.
      chi2 = 0d0
      chi2_seismo = 0d0
      chi2_spectro = 0d0
      chi2_radial = 0d0
      chi2_delta_nu = 0d0
      chi2_nu_max = 0d0
      chi2_r_010_ratios = 0d0
      chi2_r_02_ratios = 0d0
      chi2_frequencies = 0d0
      chi2_seismo_fraction = 0.5d0
      chi2_seismo_freq_fraction = 1d0
      chi2_seismo_delta_nu_fraction = 0d0
      chi2_seismo_nu_max_fraction = 0d0
      chi2_seismo_r_010_fraction = 0d0
      chi2_seismo_r_02_fraction = 0d0
      normalize_chi2_seismo_frequencies = .false.
      normalize_chi2_seismo_r_010 = .false.
      normalize_chi2_seismo_r_02 = .false.
      normalize_chi2_spectro = .false.
      trace_chi2_seismo_delta_nu_info = .false.
      trace_chi2_seismo_nu_max_info = .false.
      trace_chi2_seismo_ratios_info = .false.
      trace_chi2_seismo_frequencies_info = .false.
      trace_chi2_spectro_info = .false.
      trace_time_in_oscillation_code = .false.
      trace_limits = .false.
      include_age_in_chi2_spectro = .false.
      age_target = 0d0
      age_sigma = 1d0
      include_constraint_in_chi2_spectro(:) = .false.
      constraint_value(:) = 0d0
      constraint_target(:) = 0d0
      constraint_sigma(:) = 1d0
      do i = 1, max_constraints
         constraint_name(i) = ''
         sigmas_coeff_for_constraint_limit(i) = 0d0
      end do
      do i = 1, max_parameters
         param(i) = 0d0
         param_name(i) = ''
         vary_param(i) = .false.
         first_param(i) = 0d0
         min_param(i) = 0d0
         max_param(i) = 0d0
         delta_param(i) = 0d0
      end do
      s%nu_max = 3090d0
      s%nu_max_sun = 3090d0
      s%star_age = 4.57d9
      s%model_number = 42
      s%use_other_astero_freq_corr = .false.
      use_other_after_get_chi2 = .false.
      use_other_adipls_mode_info = .false.
      adipls_irotkr = 0
      adipls_nprtkr = 0
      adipls_igm1kr = 0
      adipls_npgmkr = 0
      add_center_point = .true.
      keep_surface_point = .false.
      add_atmosphere = .false.
      do_redistribute_mesh = .false.
      astero_results_dbl_format = '(1pes20.10)'
      astero_results_int_format = '(i20)'
      astero_results_txt_format = '(a20)'
      astero_results_directory = 'astero_out'
      sample_results_prefix = 'sample_'
      sample_results_postfix = '.data'
      num_digits = 4
      model_num_digits = 5
   end subroutine reset_astero_state

   ! ------------------------------------------------------------------
   ! 1. check_search_controls & get_max_sequence
   ! ------------------------------------------------------------------
   subroutine emit_control_and_sequence_cases()
      integer :: err_code, ms_i, ms_n, i
      real(dp) :: seq1(12), seq2(7), seq3(7), seq4(2)

      call reset_astero_state()
      nl(0) = 5
      freq_target(0, 1:5) = [1800d0, 1935d0, 2070d0, 2205d0, 2340d0]
      call check_search_controls(err_code)
      call emit_i32('chk_ctrl_valid', 'output', 'ierr', '0', err_code)

      nl(0) = 3
      freq_target(0, 1:3) = [1800d0, 1935d0, 1935d0]
      call check_search_controls(err_code)
      call emit_i32('chk_ctrl_equal', 'output', 'ierr', '0', err_code)

      nl(0) = 3
      freq_target(0, 1:3) = [1800d0, 2070d0, 1935d0]
      call check_search_controls(err_code)
      call emit_i32('chk_ctrl_desc', 'output', 'ierr', '0', err_code)

      nl(0) = 0
      call check_search_controls(err_code)
      call emit_i32('chk_ctrl_empty', 'output', 'ierr', '0', err_code)

      ! get_max_sequence
      call reset_astero_state()
      delta_nu = 134.9d0
      seq1 = [ &
         2264.15d0, 2398.27d0, 2532.91d0, 2667.80d0, &
         2802.71d0, 2937.65d0, 3072.81d0, 3207.99d0, &
         3343.10d0, 3478.22d0, 3613.38d0, 3748.55d0 ]
      do i = 1, 12
         call emit_f64('max_seq_fast', 'input', 'l0_obs', char(48+i/10)//char(48+mod(i,10)), seq1(i))
      end do
      call emit_f64('max_seq_fast', 'input', 'delta_nu', '0', delta_nu)
      call get_max_sequence(12, seq1, ms_i, ms_n)
      call emit_i32('max_seq_fast', 'output', 'max_seq_i', '0', ms_i)
      call emit_i32('max_seq_fast', 'output', 'max_seq_n', '0', ms_n)

      delta_nu = 100.0d0
      seq2 = [1000d0, 1100d0, 1300d0, 1400d0, 1500d0, 1600d0, 1760d0]
      do i = 1, 7
         call emit_f64('max_seq_gap', 'input', 'l0_obs', char(48+i), seq2(i))
      end do
      call emit_f64('max_seq_gap', 'input', 'delta_nu', '0', delta_nu)
      call get_max_sequence(7, seq2, ms_i, ms_n)
      call emit_i32('max_seq_gap', 'output', 'max_seq_i', '0', ms_i)
      call emit_i32('max_seq_gap', 'output', 'max_seq_n', '0', ms_n)

      seq3 = [1000d0, 1100d0, 1200d0, 1400d0, 1500d0, 1600d0, 1700d0]
      do i = 1, 7
         call emit_f64('max_seq_tie', 'input', 'l0_obs', char(48+i), seq3(i))
      end do
      call emit_f64('max_seq_tie', 'input', 'delta_nu', '0', delta_nu)
      call get_max_sequence(7, seq3, ms_i, ms_n)
      call emit_i32('max_seq_tie', 'output', 'max_seq_i', '0', ms_i)
      call emit_i32('max_seq_tie', 'output', 'max_seq_n', '0', ms_n)

      seq4 = [1500d0, 1600d0]
      call get_max_sequence(1, seq4(1:1), ms_i, ms_n)
      call emit_i32('max_seq_single', 'output', 'max_seq_i', '0', ms_i)
      call emit_i32('max_seq_single', 'output', 'max_seq_n', '0', ms_n)
   end subroutine emit_control_and_sequence_cases

   ! ------------------------------------------------------------------
   ! 2. get_frequency_ratios, get_r02_frequency_ratios, interpolate_ratio_*
   ! ------------------------------------------------------------------
   subroutine emit_ratio_and_interp_cases()
      integer :: i, rn, l0f, l1f
      real(dp) :: f0(8), s0(8), f1(8), s1(8), f2(7), s2(7)
      real(dp) :: mf0(8), mf1(8), mf2(7), mr01(8), mr10(8), mr02(8)
      real(dp) :: mfreq(6), mrat010(6), mrat02(6), sig02(6), val
      character(len=8) :: idxbuf

      call reset_astero_state()
      delta_nu = 135.0d0
      nl(0) = 8; nl(1) = 8; nl(2) = 7
      f0 = [2076.96d0, 2212.14d0, 2347.11d0, 2482.22d0, 2617.34d0, 2752.49d0, 2887.62d0, 3022.78d0]
      s0 = [0.18d0, 0.15d0, 0.14d0, 0.12d0, 0.11d0, 0.13d0, 0.16d0, 0.21d0]
      f1 = [2012.30d0, 2147.42d0, 2282.58d0, 2417.61d0, 2552.73d0, 2687.90d0, 2823.04d0, 2958.21d0]
      s1 = [0.22d0, 0.19d0, 0.16d0, 0.15d0, 0.14d0, 0.14d0, 0.17d0, 0.23d0]
      f2 = [2067.50d0, 2202.80d0, 2337.90d0, 2473.10d0, 2608.35d0, 2743.65d0, 2878.90d0]
      s2 = [0.35d0, 0.30d0, 0.25d0, 0.22d0, 0.24d0, 0.28d0, 0.32d0]

      freq_target(0, 1:8) = f0; freq_sigma(0, 1:8) = s0
      freq_target(1, 1:8) = f1; freq_sigma(1, 1:8) = s1
      freq_target(2, 1:7) = f2; freq_sigma(2, 1:7) = s2

      do i = 1, 8
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_obs', 'input', 'f0', idxbuf, f0(i))
         call emit_f64('ratios_obs', 'input', 's0', idxbuf, s0(i))
         call emit_f64('ratios_obs', 'input', 'f1', idxbuf, f1(i))
         call emit_f64('ratios_obs', 'input', 's1', idxbuf, s1(i))
      end do
      do i = 1, 7
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_obs', 'input', 'f2', idxbuf, f2(i))
         call emit_f64('ratios_obs', 'input', 's2', idxbuf, s2(i))
      end do

      call get_frequency_ratios(.true., 8, f0, 8, f1, ratios_n, ratios_l0_first, ratios_l1_first, ratios_r01, ratios_r10)
      call emit_i32('ratios_obs', 'output', 'ratios_n', '0', ratios_n)
      call emit_i32('ratios_obs', 'output', 'ratios_l0_first', '0', ratios_l0_first)
      call emit_i32('ratios_obs', 'output', 'ratios_l1_first', '0', ratios_l1_first)
      do i = 1, ratios_n
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_obs', 'output', 'ratios_r01', idxbuf, ratios_r01(i))
         call emit_f64('ratios_obs', 'output', 'ratios_r10', idxbuf, ratios_r10(i))
         call emit_f64('ratios_obs', 'output', 'sigmas_r01', idxbuf, sigmas_r01(i))
         call emit_f64('ratios_obs', 'output', 'sigmas_r10', idxbuf, sigmas_r10(i))
      end do

      ! get_r02_frequency_ratios (init = .true.)
      call get_r02_frequency_ratios(.true., 8, f0, 8, f1, 7, f2, ratios_r02)
      do i = 1, ratios_n
         write(idxbuf, '(I0)') i
         call emit_i32('ratios_obs', 'output', 'i2_for_r02', idxbuf, i2_for_r02(i))
         call emit_f64('ratios_obs', 'output', 'ratios_r02', idxbuf, ratios_r02(i))
         call emit_f64('ratios_obs', 'output', 'sigmas_r02', idxbuf, sigmas_r02(i))
      end do

      ! Model pass (init = .false.) with shifted frequencies
      mf0 = f0 - 1.25d0
      mf1 = f1 - 1.15d0
      mf2 = f2 - 1.05d0
      do i = 1, 8
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_model', 'input', 'mf0', idxbuf, mf0(i))
         call emit_f64('ratios_model', 'input', 'mf1', idxbuf, mf1(i))
      end do
      do i = 1, 7
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_model', 'input', 'mf2', idxbuf, mf2(i))
      end do
      call get_frequency_ratios(.false., 8, mf0, 8, mf1, rn, l0f, l1f, mr01, mr10)
      call emit_i32('ratios_model', 'output', 'model_ratios_n', '0', rn)
      call emit_i32('ratios_model', 'output', 'model_l0_first', '0', l0f)
      call emit_i32('ratios_model', 'output', 'model_l1_first', '0', l1f)
      do i = 1, rn
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_model', 'output', 'model_r01', idxbuf, mr01(i))
         call emit_f64('ratios_model', 'output', 'model_r10', idxbuf, mr10(i))
      end do
      call get_r02_frequency_ratios(.false., 8, mf0, 8, mf1, 7, mf2, mr02)
      do i = 1, ratios_n
         write(idxbuf, '(I0)') i
         call emit_f64('ratios_model', 'output', 'model_r02', idxbuf, mr02(i))
      end do

      ! interpolate_ratio_r010 & interpolate_ratio_r02 (including sigmas_r02 == 0 skipping & NaN)
      call reset_astero_state()
      ratios_n = 4
      mfreq = [2100d0, 2235d0, 2370d0, 2505d0, 2640d0, 2775d0]
      mrat010 = [0.025d0, 0.028d0, 0.031d0, 0.034d0, 0.037d0, 0.040d0]
      val = interpolate_ratio_r010(2000d0, 0, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'below', '0', val)
      val = interpolate_ratio_r010(2302.5d0, 0, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'interior', '0', val)
      val = interpolate_ratio_r010(2600d0, 0, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'above', '0', val)
      ratios_n = 3
      val = interpolate_ratio_r010(2235d0, 1, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'offset_first', '0', val)
      ratios_n = 4
      val = interpolate_ratio_r010(nan_q(), 0, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'nan_q', '0', val)
      ratios_n = 0
      val = interpolate_ratio_r010(2300d0, 0, mfreq(1:4), mrat010(1:4))
      call emit_f64('interp_r010', 'output', 'empty_n0', '0', val)

      call reset_astero_state()
      nl(0) = 6
      sig02 = [0.01d0, 0d0, 0.02d0, 0d0, 0.03d0, 0.04d0]
      sigmas_r02(1:6) = sig02
      mrat02 = [0.080d0, 0.999d0, 0.072d0, 0.888d0, 0.064d0, 0.056d0]
      val = interpolate_ratio_r02(2050d0, mfreq, mrat02)
      call emit_f64('interp_r02', 'output', 'below', '0', val)
      val = interpolate_ratio_r02(2302.5d0, mfreq, mrat02)
      call emit_f64('interp_r02', 'output', 'across_zero_sigma', '0', val)
      val = interpolate_ratio_r02(2505d0, mfreq, mrat02)
      call emit_f64('interp_r02', 'output', 'on_zero_sigma', '0', val)
      val = interpolate_ratio_r02(2900d0, mfreq, mrat02)
      call emit_f64('interp_r02', 'output', 'above', '0', val)
      val = interpolate_ratio_r02(nan_q(), mfreq, mrat02)
      call emit_f64('interp_r02', 'output', 'nan_q', '0', val)
   end subroutine emit_ratio_and_interp_cases

   ! ------------------------------------------------------------------
   ! 3. init_obs_data, interpolate_l0_inertia, surface corrections
   ! ------------------------------------------------------------------
   subroutine emit_obs_and_surface_corr_cases()
      integer :: i, l, err_code
      real(dp) :: out_val, a_fit, b_fit, a3_fit, a1_fit
      real(dp) :: l0f(6), l0i(6), l0obs(6), l0fc(6), l1obs(4), l1f(4), l1fc(4), l1i(4)
      real(dp) :: obs_all(0:3, max_nl), sig_all(0:3, max_nl)
      real(dp) :: mod_all(0:3, max_nl), corr_all(0:3, max_nl), in_all(0:3, max_nl)
      integer :: nls(0:3)
      type(auto_diff_real_2var_order1) :: ad_res
      character(len=8) :: idxbuf

      ! init_obs_data: Case A (WLS delta_nu with preset l0_n_obs), Case B (auto l0_n_obs + ratios with preset delta_nu)
      call reset_astero_state()
      correction_scheme = 'kjeldsen'
      delta_nu = -1d0
      delta_nu_sigma = -1d0
      nu_max = 3090d0
      nu_max_sigma = 100d0
      nl(0) = 6; nl(1) = 4; nl(2) = 4; nl(3) = 0
      l0_n_obs(1:6) = [18, 19, 20, 21, 22, 23]
      freq_target(0, 1:6) = [2550d0, 2685d0, 2820d0, 2955d0, 3090d0, 3225d0]
      freq_sigma(0, 1:6)  = [0.15d0, 0.14d0, 0.13d0, 0.12d0, 0.14d0, 0.18d0]
      freq_target(1, 1:4) = [2615d0, 2750d0, 2885d0, 3020d0]
      freq_sigma(1, 1:4)  = [0.20d0, 0.19d0, 0.18d0, 0.21d0]
      freq_target(2, 1:4) = [2675d0, 2810d0, 2945d0, 3080d0]
      freq_sigma(2, 1:4)  = [0.30d0, 0.25d0, 0.25d0, 0.30d0]
      call init_obs_data(err_code)
      call emit_i32('init_obs_wls', 'output', 'ierr', '0', err_code)
      call emit_f64('init_obs_wls', 'output', 'delta_nu', '0', delta_nu)
      call emit_f64('init_obs_wls', 'output', 'delta_nu_sigma', '0', delta_nu_sigma)
      call emit_f64('init_obs_wls', 'output', 'avg_nu_obs', '0', avg_nu_obs)
      call emit_f64('init_obs_wls', 'output', 'avg_radial_n', '0', avg_radial_n)

      call reset_astero_state()
      correction_scheme = 'kjeldsen'
      chi2_seismo_r_010_fraction = 0.2d0
      chi2_seismo_r_02_fraction = 0.2d0
      delta_nu = 135.0d0
      nu_max = 3090d0
      nl(0) = 6; nl(1) = 4; nl(2) = 4; nl(3) = 0
      l0_n_obs(:) = -1
      freq_target(0, 1:6) = [2550d0, 2685d0, 2820d0, 2955d0, 3090d0, 3225d0]
      freq_sigma(0, 1:6)  = [0.15d0, 0.14d0, 0.13d0, 0.12d0, 0.14d0, 0.18d0]
      freq_target(1, 1:4) = [2615d0, 2750d0, 2885d0, 3020d0]
      freq_sigma(1, 1:4)  = [0.20d0, 0.19d0, 0.18d0, 0.21d0]
      freq_target(2, 1:4) = [2675d0, 2810d0, 2945d0, 3080d0]
      freq_sigma(2, 1:4)  = [0.30d0, 0.25d0, 0.25d0, 0.30d0]
      call init_obs_data(err_code)
      call emit_i32('init_obs_kjeldsen', 'output', 'ierr', '0', err_code)
      call emit_f64('init_obs_kjeldsen', 'output', 'avg_nu_obs', '0', avg_nu_obs)
      call emit_f64('init_obs_kjeldsen', 'output', 'avg_radial_n', '0', avg_radial_n)
      call emit_i32('init_obs_kjeldsen', 'output', 'ratios_n', '0', ratios_n)
      call emit_f64('init_obs_kjeldsen', 'output', 'ratios_r01_1', '0', ratios_r01(1))
      call emit_f64('init_obs_kjeldsen', 'output', 'ratios_r02_2', '0', ratios_r02(2))
      do i = 1, 6
         write(idxbuf, '(I0)') i
         call emit_i32('init_obs_kjeldsen', 'output', 'l0_n_obs', idxbuf, l0_n_obs(i))
      end do

      ! interpolate_l0_inertia & astero_interpolate_l0_inertia
      call reset_astero_state()
      nl(0) = 5
      model_freq(0, 1:5) = [2000d0, 2200d0, 2400d0, 2600d0, 2800d0]
      model_inertia(0, 1:5) = [1d-6, 4d-7, 1.5d-7, 8d-8, 5d-8]
      out_val = interpolate_l0_inertia(1800d0)
      call emit_f64('interp_l0_in', 'output', 'below', '0', out_val)
      out_val = interpolate_l0_inertia(2300d0)
      call emit_f64('interp_l0_in', 'output', 'interior', '0', out_val)
      out_val = astero_interpolate_l0_inertia(2300d0)
      call emit_f64('interp_l0_in', 'output', 'astero_lib_interior', '0', out_val)
      out_val = interpolate_l0_inertia(3000d0)
      call emit_f64('interp_l0_in', 'output', 'above', '0', out_val)
      out_val = interpolate_l0_inertia(nan_q())
      call emit_f64('interp_l0_in', 'output', 'nan_q', '0', out_val)
      nl(0) = 0
      out_val = interpolate_l0_inertia(2300d0)
      call emit_f64('interp_l0_in', 'output', 'empty_nl0', '0', out_val)
      nl(0) = 1
      out_val = interpolate_l0_inertia(nan_q())
      call emit_f64('interp_l0_in', 'output', 'n1_nan', '0', out_val)

      ! get_kjeldsen_radial_freq_corr & astero_get_kjeldsen_radial_freq_corr & nonradial
      l0obs = [2000d0, 2200d0, -1d0, 2600d0, 2800d0, 3000d0]
      l0f = [2002d0, 2203d0, 2404d0, 2605d0, 2807d0, 3009d0]
      l0i = [1.2d-6, 5.0d-7, 2.0d-7, 1.0d-7, 6.0d-8, 4.0d-8]
      l0fc = -999d0
      call get_kjeldsen_radial_freq_corr(-4.5d0, 4.9d0, 3090d0, 1.0d0, .true., 6, l0obs, l0f, l0fc, l0i)
      do i = 1, 6
         write(idxbuf, '(I0)') i
         call emit_f64('kjeldsen_rad', 'output', 'chk_true', idxbuf, l0fc(i))
      end do
      l0fc = -999d0
      call astero_get_kjeldsen_radial_freq_corr(-4.5d0, 4.9d0, 3090d0, 1.0d0, .false., 6, l0obs, l0f, l0fc, l0i)
      do i = 1, 6
         write(idxbuf, '(I0)') i
         call emit_f64('kjeldsen_rad', 'output', 'astero_lib_chk_false', idxbuf, l0fc(i))
      end do
      l0fc = -999d0
      call get_kjeldsen_radial_freq_corr(-4.5d0, 0d0, 3090d0, 1.0d0, .false., 6, l0obs, l0f, l0fc, l0i)
      call emit_f64('kjeldsen_rad', 'output', 'bad_b_1', '1', l0fc(1))

      call reset_astero_state()
      nl(0) = 6
      model_freq(0, 1:6) = l0f
      model_inertia(0, 1:6) = l0i
      l1obs = [2100d0, -1d0, 2500d0, 2700d0]
      l1f = [2102d0, 2303d0, 2504d0, 2705d0]
      l1i = [9.0d-7, 4.0d-7, 2.0d-7, 1.0d-7]
      l1fc = -999d0
      call get_kjeldsen_nonradial_freq_corr(-4.5d0, 4.9d0, 3090d0, 0.95d0, .true., 4, l1obs, l1f, l1fc, l1i, l0i)
      do i = 1, 4
         write(idxbuf, '(I0)') i
         call emit_f64('kjeldsen_nonrad', 'output', 'chk_true', idxbuf, l1fc(i))
      end do

      ! power_law and sonoi autodiff kernels
      ad_res = power_law(2500d0, 3090d0, -4.2d0, 4.9d0)
      call emit_f64('power_law_fn', 'output', 'val', 'pos', ad_res%val)
      call emit_f64('power_law_fn', 'output', 'd1val1', 'pos', ad_res%d1val1)
      call emit_f64('power_law_fn', 'output', 'd1val2', 'pos', ad_res%d1val2)

      ad_res = sonoi(2500d0, 3090d0, -4.2d0, 4.9d0)
      call emit_f64('sonoi_fn', 'output', 'val', 'pos', ad_res%val)
      call emit_f64('sonoi_fn', 'output', 'd1val1', 'pos', ad_res%d1val1)
      call emit_f64('sonoi_fn', 'output', 'd1val2', 'pos', ad_res%d1val2)

      ad_res = sonoi(2500d0, 3090d0, -4.2d0, -2.5d0)
      call emit_f64('sonoi_fn', 'output', 'val', 'neg_b', ad_res%val)
      call emit_f64('sonoi_fn', 'output', 'd1val1', 'neg_b', ad_res%d1val1)
      call emit_f64('sonoi_fn', 'output', 'd1val2', 'neg_b', ad_res%d1val2)

      ! Shared fixture for all surface correction schemes
      call reset_astero_state()
      correction_factor = 1.0d0
      nls = [5, 4, 3, 0]
      obs_all(:,:) = 0d0; sig_all(:,:) = 1d0; mod_all(:,:) = 0d0; in_all(:,:) = 0d0
      obs_all(0, 1:5) = [2264.15d0, 2398.27d0, 2532.91d0, 2667.80d0, 2802.71d0]
      sig_all(0, 1:5) = [0.20d0, 0.15d0, 0.14d0, 0.15d0, 0.22d0]
      mod_all(0, 1:5) = [2265.10d0, 2399.80d0, 2535.20d0, 2671.00d0, 2807.10d0]
      in_all(0, 1:5)  = [2.0d-7, 1.4d-7, 1.0d-7, 7.5d-8, 5.8d-8]

      obs_all(1, 1:4) = [2329.50d0, 2463.80d0, 2598.40d0, 2733.10d0]
      sig_all(1, 1:4) = [0.22d0, 0.18d0, 0.17d0, 0.20d0]
      mod_all(1, 1:4) = [2330.60d0, 2465.50d0, 2600.90d0, 2736.70d0]
      in_all(1, 1:4)  = [2.5d-7, 1.6d-7, 1.1d-7, 8.2d-8]

      obs_all(2, 1:3) = [2391.20d0, 2525.90d0, 2660.70d0]
      sig_all(2, 1:3) = [0.30d0, 0.25d0, 0.28d0]
      mod_all(2, 1:3) = [2392.40d0, 2527.80d0, 2663.50d0]
      in_all(2, 1:3)  = [3.1d-7, 1.9d-7, 1.3d-7]

      nl(:) = nls(:)
      model_freq(:,:) = mod_all(:,:)
      model_inertia(:,:) = in_all(:,:)

      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('surf_fixture', 'input', 'obs', idxbuf, obs_all(l, i))
            call emit_f64('surf_fixture', 'input', 'sig', idxbuf, sig_all(l, i))
            call emit_f64('surf_fixture', 'input', 'mod', idxbuf, mod_all(l, i))
            call emit_f64('surf_fixture', 'input', 'in', idxbuf, in_all(l, i))
         end do
      end do

      ! cubic_all (.false. and .true.)
      corr_all = mod_all
      call get_cubic_all_freq_corr(a3_fit, .false., nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('cubic_all', 'output', 'a3', '0', a3_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('cubic_all', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      corr_all = mod_all
      call get_cubic_all_freq_corr(a3_fit, .true., nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('cubic_rad_only', 'output', 'a3', '0', a3_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('cubic_rad_only', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      ! combined_all (.false. and .true.)
      corr_all = mod_all
      call get_combined_all_freq_corr(a3_fit, a1_fit, .false., nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('combined_all', 'output', 'a3', '0', a3_fit)
      call emit_f64('combined_all', 'output', 'a1', '0', a1_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('combined_all', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      corr_all = mod_all
      call get_combined_all_freq_corr(a3_fit, a1_fit, .true., nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('combined_rad_only', 'output', 'a3', '0', a3_fit)
      call emit_f64('combined_rad_only', 'output', 'a1', '0', a1_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('combined_rad_only', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      ! power_law_all (.false. and radial-only with nl=[5,0,0,0] so Q(1:3) uninitialized bug is not hit)
      corr_all = mod_all
      call get_power_law_all_freq_corr(a_fit, b_fit, .false., 3090d0, nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('power_law_all', 'output', 'a', '0', a_fit)
      call emit_f64('power_law_all', 'output', 'b', '0', b_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('power_law_all', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      corr_all = mod_all
      call get_power_law_all_freq_corr(a_fit, b_fit, .true., 3090d0, [5, 0, 0, 0], obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('power_law_rad_only', 'output', 'a', '0', a_fit)
      call emit_f64('power_law_rad_only', 'output', 'b', '0', b_fit)
      do i = 1, 5
         write(idxbuf, '(I0)') i
         call emit_f64('power_law_rad_only', 'output', 'corr0', idxbuf, corr_all(0, i))
      end do

      ! sonoi_all (.false. and radial-only with nl=[5,0,0,0])
      corr_all = mod_all
      call get_sonoi_all_freq_corr(a_fit, b_fit, .false., 3090d0, nls, obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('sonoi_all', 'output', 'a', '0', a_fit)
      call emit_f64('sonoi_all', 'output', 'b', '0', b_fit)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64('sonoi_all', 'output', 'corr', idxbuf, corr_all(l, i))
         end do
      end do

      corr_all = mod_all
      call get_sonoi_all_freq_corr(a_fit, b_fit, .true., 3090d0, [5, 0, 0, 0], obs_all, sig_all, mod_all, corr_all, in_all)
      call emit_f64('sonoi_rad_only', 'output', 'a', '0', a_fit)
      call emit_f64('sonoi_rad_only', 'output', 'b', '0', b_fit)
      do i = 1, 5
         write(idxbuf, '(I0)') i
         call emit_f64('sonoi_rad_only', 'output', 'corr0', idxbuf, corr_all(0, i))
      end do

      ! Dispatch via get_freq_corr with save_next_best_at_higher/lower_frequency = .true.
      call run_freq_corr_dispatch('kjeldsen', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('none', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('cubic', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('combined', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('power_law', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('sonoi', .false., nls, obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('cubic', .true., [5, 0, 0, 0], obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('combined', .true., [5, 0, 0, 0], obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('power_law', .true., [5, 0, 0, 0], obs_all, sig_all, mod_all, in_all)
      call run_freq_corr_dispatch('sonoi', .true., [5, 0, 0, 0], obs_all, sig_all, mod_all, in_all)
   end subroutine emit_obs_and_surface_corr_cases

   subroutine run_freq_corr_dispatch(scheme, rad_only, nls, obs_all, sig_all, mod_all, in_all)
      character(len=*), intent(in) :: scheme
      logical, intent(in) :: rad_only
      integer, intent(in) :: nls(0:3)
      real(dp), intent(in), dimension(0:3, max_nl) :: obs_all, sig_all, mod_all, in_all
      integer :: err_code, l, i
      character(len=32) :: cid, idxbuf

      call reset_astero_state()
      nl(:) = nls(:)
      freq_target(:,:) = obs_all(:,:)
      freq_sigma(:,:) = sig_all(:,:)
      model_freq(:,:) = mod_all(:,:)
      model_inertia(:,:) = in_all(:,:)
      model_freq_alt_up(:,:) = mod_all(:,:)
      model_inertia_alt_up(:,:) = in_all(:,:)
      model_freq_alt_down(:,:) = mod_all(:,:)
      model_inertia_alt_down(:,:) = in_all(:,:)
      model_freq_alt_up(1:3,:) = mod_all(1:3,:) + 2.5d0
      model_inertia_alt_up(1:3,:) = in_all(1:3,:) * 1.1d0
      model_freq_alt_down(1:3,:) = mod_all(1:3,:) - 2.5d0
      model_inertia_alt_down(1:3,:) = in_all(1:3,:) * 0.9d0

      correction_scheme = trim(scheme)
      correction_b = 4.9d0
      correction_factor = 1.0d0
      a_div_r = -4.2d0
      correction_r = 1.005d0
      nu_max = 3090d0
      s%nu_max = 3090d0
      s%nu_max_sun = 3090d0
      save_next_best_at_higher_frequency = .true.
      save_next_best_at_lower_frequency = .true.

      call get_freq_corr(s, rad_only, err_code)
      if (rad_only) then
         cid = 'dispatch_' // trim(scheme) // '_rad'
      else
         cid = 'dispatch_' // trim(scheme)
      end if
      call emit_i32(cid, 'output', 'ierr', '0', err_code)
      call emit_f64(cid, 'output', 'surf_coef1', '0', surf_coef1)
      call emit_f64(cid, 'output', 'surf_coef2', '0', surf_coef2)
      do l = 0, 2
         do i = 1, nls(l)
            write(idxbuf, '(I0,"_",I0)') l, i
            call emit_f64(cid, 'output', 'corr', idxbuf, model_freq_corr(l, i))
            if (l >= 1) then
               call emit_f64(cid, 'output', 'alt_up', idxbuf, model_freq_corr_alt_up(l, i))
               call emit_f64(cid, 'output', 'alt_down', idxbuf, model_freq_corr_alt_down(l, i))
            end if
         end do
      end do
   end subroutine run_freq_corr_dispatch

   ! ------------------------------------------------------------------
   ! 4. get_chi2 & get_chi2_spectro
   ! ------------------------------------------------------------------
   subroutine emit_chi2_cases()
      integer :: err_code
      real(dp) :: c2, c2sp

      call reset_astero_state()
      nl(0:2) = [3, 2, 2]
      freq_target(0, 1:3) = [2200d0, 2335d0, 2470d0]
      freq_sigma(0, 1:3)  = [0.2d0, 0.15d0, 0.25d0]
      model_freq(0, 1:3) = [2200d0, 2335d0, 2470d0]
      model_freq_corr(0, 1:3) = [2200.2d0, 2335.1d0, 2469.7d0]
      freq_target(1, 1:2) = [2265d0, 2400d0]
      freq_sigma(1, 1:2)  = [0.2d0, 0.2d0]
      model_freq(1, 1:2) = [2265d0, 2400d0]
      model_freq_corr(1, 1:2) = [2265.1d0, 2399.8d0]
      freq_target(2, 1:2) = [2325d0, 2460d0]
      freq_sigma(2, 1:2)  = [0.3d0, 0.3d0]
      model_freq(2, 1:2) = [2325d0, 2460d0]
      model_freq_corr(2, 1:2) = [2325.3d0, 2460.2d0]

      delta_nu = 135.0d0; delta_nu_sigma = 0.5d0; delta_nu_model = 135.4d0
      nu_max = 3090d0; nu_max_sigma = 80d0; nu_max_model = 3120d0
      ratios_n = 2
      ratios_l0_first = 0; ratios_l1_first = 0
      ratios_r01(1:2) = [0.025d0, 0.028d0]; sigmas_r01(1:2) = [0.002d0, 0.003d0]
      model_ratios_r01(1:2) = [0.026d0, 0.029d0]
      ratios_r10(1:2) = [0.024d0, 0.027d0]; sigmas_r10(1:2) = [0.002d0, 0.003d0]
      model_ratios_r10(1:2) = [0.025d0, 0.0265d0]
      ratios_r02(1:3) = [0.080d0, 0d0, 0.070d0]; sigmas_r02(1:3) = [0.005d0, 0d0, 0.004d0]
      model_ratios_r02(1:3) = [0.082d0, 0.9d0, 0.071d0]

      include_constraint_in_chi2_spectro(1) = .true.
      constraint_target(1) = 0d0; constraint_sigma(1) = 1d0; constraint_value(1) = sqrt(1.5d0)
      chi2_seismo_fraction = 0.667d0
      chi2_seismo_delta_nu_fraction = 0.1d0
      chi2_seismo_nu_max_fraction = 0.1d0
      chi2_seismo_r_010_fraction = 0.25d0
      chi2_seismo_r_02_fraction = 0.25d0
      chi2_seismo_freq_fraction = 0.3d0
      normalize_chi2_seismo_frequencies = .true.
      normalize_chi2_seismo_r_010 = .true.
      normalize_chi2_seismo_r_02 = .true.
      chi2_delta_nu = pow2((delta_nu - delta_nu_model)/delta_nu_sigma)
      chi2_nu_max = pow2((nu_max - nu_max_model)/nu_max_sigma)
      chi2_radial = ( &
         pow2((model_freq_corr(0,1) - freq_target(0,1))/freq_sigma(0,1)) + &
         pow2((model_freq_corr(0,2) - freq_target(0,2))/freq_sigma(0,2)) + &
         pow2((model_freq_corr(0,3) - freq_target(0,3))/freq_sigma(0,3))) / 3d0

      c2 = get_chi2(s, 3, .false., err_code)
      call emit_i32('chi2_full', 'output', 'ierr', '0', err_code)
      call emit_f64('chi2_full', 'output', 'chi2', '0', c2)
      call emit_f64('chi2_full', 'output', 'chi2_seismo', '0', chi2_seismo)
      call emit_f64('chi2_full', 'output', 'chi2_radial', '0', chi2_radial)
      call emit_f64('chi2_full', 'output', 'chi2_delta_nu', '0', chi2_delta_nu)
      call emit_f64('chi2_full', 'output', 'chi2_nu_max', '0', chi2_nu_max)
      call emit_f64('chi2_full', 'output', 'chi2_r_010_ratios', '0', chi2_r_010_ratios)
      call emit_f64('chi2_full', 'output', 'chi2_r_02_ratios', '0', chi2_r_02_ratios)
      call emit_f64('chi2_full', 'output', 'chi2_frequencies', '0', chi2_frequencies)

      normalize_chi2_seismo_frequencies = .false.
      normalize_chi2_seismo_r_010 = .false.
      normalize_chi2_seismo_r_02 = .false.
      c2 = get_chi2(s, 3, .false., err_code)
      call emit_f64('chi2_unnorm', 'output', 'chi2', '0', c2)
      call emit_f64('chi2_unnorm', 'output', 'chi2_seismo', '0', chi2_seismo)
      call emit_f64('chi2_unnorm', 'output', 'chi2_frequencies', '0', chi2_frequencies)

      ! get_chi2_spectro
      call reset_astero_state()
      s%star_age = 4.61d9
      include_age_in_chi2_spectro = .true.
      age_target = 4.57d9; age_sigma = 0.08d9
      include_constraint_in_chi2_spectro(1:2) = .true.
      constraint_value(1:2) = [5780d0, 4.44d0]
      constraint_target(1:2) = [5772d0, 4.438d0]
      constraint_sigma(1:2) = [65d0, 0.05d0]
      normalize_chi2_spectro = .true.
      c2sp = get_chi2_spectro(s)
      call emit_f64('chi2_spectro', 'output', 'norm_true', '0', c2sp)
      normalize_chi2_spectro = .false.
      c2sp = get_chi2_spectro(s)
      call emit_f64('chi2_spectro', 'output', 'norm_false', '0', c2sp)
   end subroutine emit_chi2_cases

   ! ------------------------------------------------------------------
   ! 5. adipls_support, adipls_support_procs, fgong/amdl, real run_adipls, get_one_el_info
   ! ------------------------------------------------------------------
   subroutine emit_adipls_and_mode_scan_cases()
      integer :: ierr_loc, i, j, nn_fg, iconst, ivar, ivers, nn_amdl, iturpr_loc, iriche_loc
      integer :: num_out, nn_210, iaa_210
      real(dp) :: data_in(8), data_out(8), cgrav_loc
      real(dp), pointer :: glob(:), var(:,:), aa_tmp(:,:), aa_work(:,:), x_out(:)
      real(dp), pointer :: l_freq(:), l_in(:)
      integer, pointer :: l_ord(:), l_em(:)
      character(len=16) :: idxbuf
      integer :: u_fg, u_adi, u_amdl
      real(dp), allocatable :: aa_210(:,:)
      real(dp) :: data_210(8)

      nullify(glob, var, aa_tmp, aa_work, x_out, l_freq, l_in, l_ord, l_em)

      ! set_adipls_controls
      para_el = 0d0; para_els1 = 0d0; para_dels = 0d0
      para_dfsig1 = 0d0; para_dfsig2 = 0d0; para_sig1 = 0d0
      para_sig2 = 0d0; para_dfsig = 0d0; para_eltrw1 = 0d0
      para_eltrw2 = 0d0; para_sgtrw1 = 0d0; para_sgtrw2 = 0d0
      ipara_nsel = 0; ipara_nsig1 = 0; ipara_nsig2 = 0; ipara_itrsig = 0
      ipara_nsig = 0; ipara_istsig = 0; ipara_inomd1 = 0; ipara_iscan = 0
      ipara_nout = 0; ipara_nprcen = 0; ipara_iper = 0
      ipara_irotkr = 0; ipara_nprtkr = 0; ipara_igm1kr = 0; ipara_npgmkr = 0
      call set_adipls_controls(1, 0, 1.0d0, 1.0d0, 1, 105, 1.5d0, 2500.0d0, 0.25d0, 2, 11, 20, 31, 40)
      call emit_f64('set_adipls_ctrls', 'output', 'para_el', '0', para_el)
      call emit_f64('set_adipls_ctrls', 'output', 'para_els1', '0', para_els1)
      call emit_f64('set_adipls_ctrls', 'output', 'para_dels', '0', para_dels)
      call emit_f64('set_adipls_ctrls', 'output', 'para_sig1', '0', para_sig1)
      call emit_f64('set_adipls_ctrls', 'output', 'para_sig2', '0', para_sig2)
      call emit_f64('set_adipls_ctrls', 'output', 'para_dfsig', '0', para_dfsig)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_nsel', '0', ipara_nsel)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_itrsig', '0', ipara_itrsig)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_iscan', '0', ipara_iscan)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_nsig', '0', ipara_nsig)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_irotkr', '0', ipara_irotkr)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_nprtkr', '0', ipara_nprtkr)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_igm1kr', '0', ipara_igm1kr)
      call emit_i32('set_adipls_ctrls', 'output', 'ipara_npgmkr', '0', ipara_npgmkr)

      ! Deterministic 5-zone FGONG text file -> read_fgong_file, fgong_amdl, store_amdl, check_arg_data, dump, read_and_store
      open(newunit=u_fg, file='test.fgong', status='replace', action='write')
      write(u_fg, '(A)') 'FGONG synthetic test model'
      write(u_fg, '(A)') 'Created for astero R2 oracle'
      write(u_fg, '(A)') 'line3'
      write(u_fg, '(A)') 'line4'
      write(u_fg, '(4I10)') 5, 15, 40, 1300
      ! glob(1..15)
      write(u_fg, '(5E16.9)') 2.0d33, 7.0d10, 3.8d33, 2.0d-2, 7.0d-1, &
         1.8d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, &
         -1.5d0, -0.5d0, 4.5d9, 5770d0, 6.67430d-8
      ! 5 points from surface inward (so fgong_amdl reverses and prepends center when var(1,1)>1d6)
      do j = 1, 5
         call emit_synthetic_fgong_zone(u_fg, j)
      end do
      close(u_fg)

      call read_fgong_file('test.fgong', nn_fg, iconst, ivar, ivers, glob, var, ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'read_ierr', '0', ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'read_nn', '0', nn_fg)
      call emit_i32('fgong_pipeline', 'output', 'read_iconst', '0', iconst)
      call emit_i32('fgong_pipeline', 'output', 'read_ivar', '0', ivar)
      call emit_i32('fgong_pipeline', 'output', 'read_ivers', '0', ivers)
      call emit_f64('fgong_pipeline', 'output', 'glob_1', '0', glob(1))
      call emit_f64('fgong_pipeline', 'output', 'glob_2', '0', glob(2))
      call emit_f64('fgong_pipeline', 'output', 'var_1_1', '0', var(1, 1))
      call emit_f64('fgong_pipeline', 'output', 'var_5_5', '0', var(5, 5))

      cgrav_loc = 6.67430d-8
      call fgong_amdl(cgrav_loc, nn_fg, iconst, ivar, ivers, glob, var, data_in, aa_tmp, nn_amdl, ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'fgong_amdl_ierr', '0', ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'fgong_amdl_nn', '0', nn_amdl)
      do i = 1, 8
         write(idxbuf, '(I0)') i
         call emit_f64('fgong_pipeline', 'output', 'fgong_data', idxbuf, data_in(i))
      end do
      do j = 1, nn_amdl
         do i = 1, 6
            write(idxbuf, '(I0,"_",I0)') i, j
            call emit_f64('fgong_pipeline', 'output', 'fgong_aa', idxbuf, aa_tmp(i, j))
         end do
      end do

      iturpr_loc = 1
      data_in(8) = 0d0
      call store_amdl(nn_amdl, 0, iturpr_loc, data_in, aa_tmp, x_out, nn_amdl, ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'store_amdl_ierr', '0', ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'store_amdl_nn', '0', nn_amdl)
      call emit_i32('fgong_pipeline', 'output', 'store_amdl_iturpr', '0', iturpr_loc)
      do j = 1, nn_amdl
         write(idxbuf, '(I0)') j
         call emit_f64('fgong_pipeline', 'output', 'store_x', idxbuf, x_out(j))
         call emit_f64('fgong_pipeline', 'output', 'store_aa1', idxbuf, aa_tmp(1, j))
         call emit_f64('fgong_pipeline', 'output', 'store_aa5', idxbuf, aa_tmp(5, j))
         call emit_f64('fgong_pipeline', 'output', 'store_aa10', idxbuf, aa_tmp(10, j))
      end do

      call check_arg_data(nn_amdl, data_in, 10, aa_tmp, x_out, ierr_loc)
      call emit_i32('check_arg_data', 'output', 'valid_ierr', '0', ierr_loc)

      call dump('tiny_test.dump', nn_fg, glob, var, ierr_loc)
      call emit_i32('fgong_pipeline', 'output', 'dump_ierr', '0', ierr_loc)
      deallocate(glob, var, aa_tmp, x_out)

      iriche_loc = 0
      iturpr_loc = 0
      call read_and_store(iriche_loc, iturpr_loc, cgrav_loc)
      call emit_i32('fgong_pipeline', 'output', 'read_and_store_nn', '0', nn_arg)

      ! store_new_oscillation_results
      call reset_astero_state()
      call store_new_oscillation_results(0, 20, 0, 1.5d-7, 2500.0d0, -1d-5, ierr_loc)
      call store_new_oscillation_results(1, 19, 0, -2.0d-7, 2550.0d0, 0d0, ierr_loc)  ! inertia < 0 skipped
      call store_new_oscillation_results(1, 20, 0, 1.8d-7, 2600.0d0, 0d0, ierr_loc)
      call store_new_oscillation_results(1, 20, 0, 1.9d-7, 2600.1d0, 0d0, ierr_loc)  ! dup skipped
      call emit_i32('store_new_osc', 'output', 'num_results', '0', num_results)
      do i = 1, num_results
         write(idxbuf, '(I0)') i
         call emit_i32('store_new_osc', 'output', 'el', idxbuf, el(i))
         call emit_i32('store_new_osc', 'output', 'order', idxbuf, order(i))
         call emit_f64('store_new_osc', 'output', 'freq', idxbuf, cyclic_freq(i))
         call emit_f64('store_new_osc', 'output', 'inertia', idxbuf, inertia(i))
      end do

      ! Load real AMDL tap fixture fast_scan_grid__call_000210.amdl.tsv and run real ADIPLS
      call write_pruned_adipls_in()
      call read_amdl_tsv(amdl_210_path, nn_210, iaa_210, data_210, aa_210)
      call reset_astero_state()
      s%model_number = 403
      s%mstar = data_210(1)
      s%photosphere_r = data_210(2) / rsun
      if (.not. associated(s%m_grav)) allocate(s%m_grav(1))
      s%m_grav(1) = data_210(1)
      delta_nu_model = 135.0d0
      delta_nu = 135.0d0

      call run_adipls(s, .true., .false., .false., .false., .false., .false., ierr_loc)
      call emit_i32('adipls_run_210', 'output', 'setup_ierr', '0', ierr_loc)

      allocate(aa(iaa_210, nn_210))
      aa(:,:) = 0d0
      aa(1:6, :) = aa_210(1:6, :)
      data(:) = data_210(:)
      iturpr_loc = 0
      call store_amdl(nn_210, 0, iturpr_loc, data, aa, x, nn, ierr_loc)
      call emit_i32('adipls_run_210', 'output', 'store_ierr', '0', ierr_loc)
      call emit_i32('adipls_run_210', 'output', 'nn_amdl', '0', nn)
      deallocate(aa_210)

      ! Call do_adipls_get_one_el_info for l=1 (store_for_adipls = .false., save_mode_info = .false.)
      call do_adipls_get_one_el_info( &
         s, 1, 2200d0, 3200d0, 105, data_210(2), standard_cgrav, data_210(1), &
         .false., .false., .false., .false., .false., &
         .false., -1, '', num_out, l_freq, l_in, l_ord, l_em, ierr_loc)
      call emit_i32('adipls_run_210', 'output', 'l1_ierr', '0', ierr_loc)
      call emit_i32('adipls_run_210', 'output', 'l1_num', '0', num_out)
      do i = 1, num_out
         write(idxbuf, '(I0)') i
         call emit_i32('adipls_run_210', 'output', 'l1_ord', idxbuf, l_ord(i))
         call emit_i32('adipls_run_210', 'output', 'l1_em', idxbuf, l_em(i))
         call emit_f64('adipls_run_210', 'output', 'l1_freq', idxbuf, l_freq(i))
         call emit_f64('adipls_run_210', 'output', 'l1_inertia', idxbuf, l_in(i))
      end do
      call show_adipls_results()

      ! Call adipls_get_one_el_info for l=0 (save_mode_info = .true. to cover adipls_mode_info)
      save_mode_model_number = 403
      call adipls_get_one_el_info( &
         s, 0, 2200d0, 3200d0, 105, data_210(2), standard_cgrav, data_210(1), &
         .false., .false., .false., .false., .false., &
         .true., l_ord(1), 'mode_l0.dat', num_out, l_freq, l_in, l_ord, l_em, ierr_loc)
      call emit_i32('adipls_run_210_l0', 'output', 'l0_ierr', '0', ierr_loc)
      call emit_i32('adipls_run_210_l0', 'output', 'l0_num', '0', num_out)
      do i = 1, num_out
         write(idxbuf, '(I0)') i
         call emit_i32('adipls_run_210_l0', 'output', 'l0_ord', idxbuf, l_ord(i))
         call emit_f64('adipls_run_210_l0', 'output', 'l0_freq', idxbuf, l_freq(i))
         call emit_f64('adipls_run_210_l0', 'output', 'l0_inertia', idxbuf, l_in(i))
      end do

      ! astero_get_one_el_info -> get_one_el_info (+ find_closest / set_to_closest / find_next_down / find_next_up)
      nl(0) = 3
      freq_target(0, 1:3) = [l_freq(1) + 0.3d0, l_freq(2) - 0.4d0, l_freq(3) + 0.2d0]
      freq_sigma(0, 1:3)  = [0.2d0, 0.2d0, 0.2d0]
      nl(1) = 3
      freq_target(1, 1:3) = [2350d0, 2500d0, 2700d0]
      freq_sigma(1, 1:3)  = [0.2d0, 0.2d0, 0.2d0]
      save_next_best_at_higher_frequency = .true.
      save_next_best_at_lower_frequency = .true.
      call astero_get_one_el_info(s, 1, 2200d0, 3200d0, 105, 1, 3, .false., 'adipls', ierr_loc)
      call emit_i32('get_one_el_210', 'output', 'l1_ierr', '0', ierr_loc)
      do i = 1, 3
         write(idxbuf, '(I0)') i
         call emit_i32('get_one_el_210', 'output', 'ord', idxbuf, model_order(1, i))
         call emit_f64('get_one_el_210', 'output', 'freq', idxbuf, model_freq(1, i))
         call emit_f64('get_one_el_210', 'output', 'in', idxbuf, model_inertia(1, i))
         call emit_f64('get_one_el_210', 'output', 'freq_up', idxbuf, model_freq_alt_up(1, i))
         call emit_f64('get_one_el_210', 'output', 'freq_dn', idxbuf, model_freq_alt_down(1, i))
      end do
   end subroutine emit_adipls_and_mode_scan_cases

   subroutine emit_synthetic_fgong_zone(ufg, j)
      integer, intent(in) :: ufg, j
      real(dp) :: vals(40)
      real(dp) :: rfrac
      vals(:) = 0d0
      ! Surface inward (j=1 outermost, j=5 near center with r > 1d6 so prepend triggers)
      rfrac = 1.0d0 - 0.19d0 * dble(j - 1)
      vals(1) = rfrac * 7.0d10
      vals(2) = log(max(1d-6, rfrac**3))
      vals(3) = 5770d0 + 2.0d6 * dble(j - 1)
      vals(4) = 1.0d5 + 1.0d15 * dble(j - 1)
      vals(5) = 1.0d-7 + 1.0d0 * dble(j - 1)
      vals(6) = 0.70d0
      vals(7) = 3.8d33
      vals(8) = 1.0d0
      vals(9) = 0.1d0
      vals(10) = 1.6666666666666667d0
      vals(11) = 0.4d0
      vals(12) = 1.0d0
      vals(13) = 2.0d8
      vals(14) = 1.0d0
      vals(15) = 2.0d0 * dble(6 - j)  ! outer point j=1 -> 10.0 <= 10 chops!
      vals(21:25) = 0.01d0
      vals(30) = 0.28d0
      write(ufg, '(5E16.9)') vals
   end subroutine emit_synthetic_fgong_zone

   subroutine write_pruned_adipls_in()
      integer :: uin
      open(newunit=uin, file='adipls.c.pruned.in', status='replace', action='write')
      write(uin, '(A)') "2  'amdl.mesa'"
      write(uin, '(A)') "9  'ttt.adipls.prt'"
      write(uin, '(A)') "11 'agsm.mesa'"
      write(uin, '(A)') "15 'ttt.adipls.ssm'"
      write(uin, '(A)') "16 'ttt.adipls.fsm'"
      write(uin, '(A)') "-1 ''"
      write(uin, '(A)') "mod.osc.cst.int.out"
      write(uin, '(A)') ",,,,,,,"
      write(uin, '(A)') ",,1,,,,,,,,,,,,,,,,,,,,"
      write(uin, '(A)') "   0,3,0,1,,,,,,,"
      write(uin, '(A)') "    1,  220,   ,    1,10,,,,,,,,"
      write(uin, '(A)') ",2,100,1000,,,,,,,,,,,,"
      write(uin, '(A)') ",,,,,,,,,,,,,,,,"
      write(uin, '(A)') "6.67430e-8"
      write(uin, '(A)') ",,0,,"
      write(uin, '(A)') "1,,,,,,,,,,,,,,,"
      write(uin, '(A)') "5,0,0.99,,,,,,,,,,,,,,"
      write(uin, '(A)') ",,,,,-1,,,,,,,,,,,,,,"
      write(uin, '(A)') "9,10,,20,1,,,,,,,,"
      write(uin, '(A)') "1,,,,,,,,,,,,,,,"
      write(uin, '(A)') "0,,,,6,,,,,,"
      write(uin, '(A)') ",,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,"
      close(uin)
   end subroutine write_pruned_adipls_in

   subroutine read_amdl_tsv(path, nn_out, iaa_out, data_out, aa_out)
      character(len=*), intent(in) :: path
      integer, intent(out) :: nn_out, iaa_out
      real(dp), intent(out) :: data_out(8)
      real(dp), allocatable, intent(out) :: aa_out(:,:)
      integer :: ua, ios, z, row
      character(len=16) :: tag
      character(len=16) :: hexes(11)
      integer(int64) :: bits

      open(newunit=ua, file=trim(path), status='old', action='read', iostat=ios)
      if (ios /= 0) stop 'failed to open tap amdl.tsv'
      read(ua, *) tag, nn_out, iaa_out
      read(ua, *) tag, hexes(1:8)
      do row = 1, 8
         read(hexes(row), '(Z16)') bits
         data_out(row) = transfer(bits, 0d0)
      end do
      allocate(aa_out(iaa_out, nn_out))
      aa_out(:,:) = 0d0
      do z = 1, nn_out
         read(ua, *) hexes(1:11)
         do row = 1, 6
            read(hexes(row), '(Z16)') bits
            aa_out(row, z) = transfer(bits, 0d0)
         end do
      end do
      close(ua)
   end subroutine read_amdl_tsv

   ! ------------------------------------------------------------------
   ! 6. astero_def, astero_run_support, extras_support
   ! ------------------------------------------------------------------
   subroutine emit_def_extras_run_support_cases()
      integer :: ierr_loc, i, j, nh, np, u_in, u_s
      real(dp) :: xvals(5), bv, sv, siv
      real(dp) :: hvals(5), pvals(4, 3)
      character(len=maxlen_history_column_name) :: hnames(5), pnames(4)
      character(len=16) :: idxbuf

      ! bobyqa_param, simplex_param, simplex_inverse
      xvals = [-1.5d0, -0.4d0, 0.0d0, 0.6d0, 1.5d0]
      do i = 1, 5
         write(idxbuf, '(I0)') i
         bv = bobyqa_param(xvals(i), 1.0d0, 0.8d0, 1.3d0)
         sv = simplex_param(xvals(i), 1.0d0, 0.8d0, 1.3d0)
         siv = simplex_inverse(sv, 1.0d0, 0.8d0, 1.3d0)
         call emit_f64('opt_param_map', 'output', 'bobyqa', idxbuf, bv)
         call emit_f64('opt_param_map', 'output', 'simplex', idxbuf, sv)
         call emit_f64('opt_param_map', 'output', 'simplex_inv', idxbuf, siv)
      end do

      ! set_sample_index_by_chi2, set_sample_averages, save/read sample, show_best
      call reset_astero_state()
      nl(0:2) = [3, 2, 2]
      freq_target(0, 1:3) = [2264.15d0, 2398.27d0, 2532.91d0]
      freq_sigma(0, 1:3)  = [0.2d0, 0.2d0, 0.2d0]
      freq_target(1, 1:2) = [2329.5d0, 2463.8d0]
      freq_sigma(1, 1:2)  = [0.2d0, 0.2d0]
      freq_target(2, 1:2) = [2391.2d0, 2525.9d0]
      freq_sigma(2, 1:2)  = [0.3d0, 0.3d0]
      ratios_n = 1
      ratios_l0_first = 1; ratios_l1_first = 1
      ratios_r01(1) = 0.025d0; sigmas_r01(1) = 0.002d0
      ratios_r10(1) = 0.024d0; sigmas_r10(1) = 0.002d0
      ratios_r02(1:3) = [0.080d0, 0d0, 0.070d0]; sigmas_r02(1:3) = [0.004d0, 0d0, 0.004d0]

      param_name(1:5) = ['initial_mass ', 'initial_Y    ', 'initial_FeH  ', 'alpha        ', 'f_ov         ']
      vary_param(1:2) = .true.
      first_param(1:5) = [1.0d0, 0.27d0, 0.0d0, 1.8d0, 0.01d0]
      constraint_name(1) = 'Teff'
      include_constraint_in_chi2_spectro(1) = .true.
      constraint_target(1) = 5772d0; constraint_sigma(1) = 65d0

      call alloc_sample_ptrs(ierr_loc)
      sample_number = 5
      min_num_samples_for_avg = 2
      max_num_samples_for_avg = 4
      avg_age_sigma_limit = 2.0d0
      avg_model_number_sigma_limit = 2.0d0

      sample_chi2(1:5) = [5.2d0, 1.1d0, 3.8d0, 0.7d0, 2.4d0]
      sample_chi2_seismo(1:5) = [4.0d0, 0.8d0, 3.0d0, 0.5d0, 1.9d0]
      sample_chi2_spectro(1:5) = [1.2d0, 0.3d0, 0.8d0, 0.2d0, 0.5d0]
      sample_age(1:5) = [4.1d9, 4.5d9, 4.3d9, 4.6d9, 4.4d9]
      sample_model_number(1:5) = [120, 150, 130, 160, 140]
      sample_delta_nu(1:5) = 135.0d0
      sample_nu_max(1:5) = 3090.0d0
      sample_surf_coef1(1:5) = -4.0d0
      sample_surf_coef2(1:5) = 1.0d0
      sample_op_code(1:5) = 0
      do j = 1, 5
         sample_param(1:5, j) = first_param(1:5)
         sample_constraint_value(1, j) = 5770d0
         sample_order(0, 1:3, j) = [16, 17, 18]
         sample_freq(0, 1:3, j) = freq_target(0, 1:3)
         sample_freq_corr(0, 1:3, j) = freq_target(0, 1:3)
         sample_inertia(0, 1:3, j) = 1d-7
         sample_order(1, 1:2, j) = [16, 17]
         sample_freq(1, 1:2, j) = freq_target(1, 1:2)
         sample_freq_corr(1, 1:2, j) = freq_target(1, 1:2)
         sample_inertia(1, 1:2, j) = 1.2d-7
         sample_order(2, 1:2, j) = [16, 17]
         sample_freq(2, 1:2, j) = freq_target(2, 1:2)
         sample_freq_corr(2, 1:2, j) = freq_target(2, 1:2)
         sample_inertia(2, 1:2, j) = 1.5d-7
         sample_ratios_r01(1, j) = 0.025d0
         sample_ratios_r10(1, j) = 0.024d0
         sample_ratios_r02(1:3, j) = ratios_r02(1:3)
      end do

      call set_sample_index_by_chi2()
      do i = 1, 5
         write(idxbuf, '(I0)') i
         call emit_i32('sample_stats', 'output', 'index_by_chi2', idxbuf, sample_index_by_chi2(i))
      end do
      call set_sample_averages()
      call emit_f64('sample_stats', 'output', 'avg_age_top', '0', avg_age_top_samples)
      call emit_f64('sample_stats', 'output', 'avg_age_sigma', '0', avg_age_sigma)
      call emit_f64('sample_stats', 'output', 'avg_mod_top', '0', avg_model_number_top_samples)
      call emit_f64('sample_stats', 'output', 'avg_mod_sigma', '0', avg_model_number_sigma)

      ! store_best_info, set_current_from_best, zero_best_info
      chi2_seismo_r_010_fraction = 0.2d0
      chi2_seismo_r_02_fraction = 0.2d0
      chi2 = 0.7d0; chi2_seismo = 0.5d0; chi2_spectro = 0.2d0
      delta_nu_model = 135.2d0; nu_max_model = 3095d0; surf_coef1 = -4.2d0; surf_coef2 = 1.01d0
      s%star_age = 4.6d9; s%model_number = 160
      model_freq(0, 1:3) = freq_target(0, 1:3)
      model_freq_corr(0, 1:3) = freq_target(0, 1:3) + 0.1d0
      model_inertia(0, 1:3) = 1.1d-7
      model_order(0, 1:3) = [16, 17, 18]
      model_ratios_r01(1) = 0.0255d0; model_ratios_r10(1) = 0.0245d0
      model_ratios_r02(1:3) = [0.081d0, 0d0, 0.071d0]
      call store_best_info(s)
      call emit_f64('best_info_ops', 'output', 'best_chi2', '0', best_chi2)
      call emit_f64('best_info_ops', 'output', 'best_freq_corr_0_1', '0', best_freq_corr(0, 1))
      chi2 = 99d0; model_freq_corr(0, 1) = 999d0
      call set_current_from_best(s)
      call emit_f64('best_info_ops', 'output', 'restored_chi2', '0', chi2)
      call emit_f64('best_info_ops', 'output', 'restored_freq_corr_0_1', '0', model_freq_corr(0, 1))
      call save_sample_results_to_file(5, 'sample_results_r2.dat', ierr_loc)
      call emit_i32('sample_file_io', 'output', 'save_ierr', '0', ierr_loc)
      open(newunit=u_s, file='best_report_r2.dat', status='replace', action='write')
      call show_best(u_s)
      close(u_s)
      call write_best(1)
      ! Note: upstream read_samples_from_file has #1389 (read1_sample_from_file omits sample_chi2),
      ! returning nonzero iostat on self-written sample tables; record save_ierr and read_ierr only.
      call read_samples_from_file('sample_results_r2.dat', ierr_loc)
      call emit_i32('sample_file_io', 'output', 'read_ierr', '0', ierr_loc)

      call zero_best_info()
      call emit_f64('best_info_ops', 'output', 'zeroed_chi2', '0', best_chi2)

      ! read_astero_search_controls & write_astero_search_controls
      open(newunit=u_in, file='inlist_astero_r2', status='replace', action='write')
      write(u_in, '(A)') '&astero_search_controls'
      write(u_in, '(A)') '  chi2_seismo_fraction = 0.65d0'
      write(u_in, '(A)') '  delta_nu = 135.25d0'
      write(u_in, '(A)') '  correction_scheme = "cubic"'
      write(u_in, '(A)') '  nl(0) = 2'
      write(u_in, '(A)') '  freq_target(0,1) = 2200.5d0'
      write(u_in, '(A)') '  freq_target(0,2) = 2335.5d0'
      write(u_in, '(A)') '  read_extra_astero_search_inlist(1) = .true.'
      write(u_in, '(A)') '  extra_astero_search_inlist_name(1) = "inlist_astero_r2_extra"'
      write(u_in, '(A)') '/'
      close(u_in)

      open(newunit=u_in, file='inlist_astero_r2_extra', status='replace', action='write')
      write(u_in, '(A)') '&astero_search_controls'
      write(u_in, '(A)') '  nu_max = 3095.5d0'
      write(u_in, '(A)') '  correction_factor = 0.85d0'
      write(u_in, '(A)') '/'
      close(u_in)

      call reset_astero_state()
      call read_astero_search_controls('inlist_astero_r2', ierr_loc)
      call emit_i32('inlist_io', 'output', 'read_ierr', '0', ierr_loc)
      call emit_f64('inlist_io', 'output', 'chi2_seismo_fraction', '0', chi2_seismo_fraction)
      call emit_f64('inlist_io', 'output', 'delta_nu', '0', delta_nu)
      call emit_f64('inlist_io', 'output', 'nu_max', '0', nu_max)
      call emit_f64('inlist_io', 'output', 'correction_factor', '0', correction_factor)
      call emit_f64('inlist_io', 'output', 'freq_0_1', '0', freq_target(0, 1))
      call emit_f64('inlist_io', 'output', 'freq_0_2', '0', freq_target(0, 2))
      call write_astero_search_controls('inlist_astero_r2_written', ierr_loc)
      call emit_i32('inlist_io', 'output', 'write_ierr', '0', ierr_loc)

      ! extras_support callbacks with minimal mock procedures
      call reset_astero_state()
      star_astero_procs%extras_controls => mock_extras_controls
      star_astero_procs%extras_startup => mock_extras_startup
      star_astero_procs%extras_finish_step => mock_extras_finish_step
      star_astero_procs%extras_after_evolve => mock_extras_after_evolve
      star_astero_procs%how_many_extra_history_columns => mock_hm_hist
      star_astero_procs%data_for_extra_history_columns => mock_data_hist
      star_astero_procs%how_many_extra_profile_columns => mock_hm_prof
      star_astero_procs%data_for_extra_profile_columns => mock_data_prof
      star_astero_procs%set_param => mock_set_param
      star_astero_procs%set_constraint_value => mock_set_constraint

      s%job%astero_just_call_my_extras_check_model = .false.
      param_name(1) = 'initial_mass'
      vary_param(1) = .true.
      next_param_to_try(1) = 1.05d0
      call astero_extras_controls(s%id, ierr_loc)
      call emit_i32('extras_callbacks', 'output', 'controls_ierr', '0', ierr_loc)
      call emit_f64('extras_callbacks', 'output', 'param_1', '0', param(1))
      nh = astero_how_many_extra_history_columns(s%id)
      call emit_i32('extras_callbacks', 'output', 'nh_hist', '0', nh)
      chi2 = 1.25d0; delta_nu_model = 135.1d0; a_div_r = -4.1d0; correction_r = 1.01d0
      best_chi2 = 0.9d0
      call astero_data_for_extra_history_columns(s%id, 5, hnames, hvals, ierr_loc)
      call emit_i32('extras_callbacks', 'output', 'data_hist_ierr', '0', ierr_loc)
      do i = 1, 5
         write(idxbuf, '(I0)') i
         call emit_f64('extras_callbacks', 'output', 'hval', idxbuf, hvals(i))
      end do
      np = astero_how_many_extra_profile_columns(s%id)
      call emit_i32('extras_callbacks', 'output', 'np_prof', '0', np)
      call astero_data_for_extra_profile_columns(s%id, 4, 3, pnames, pvals, ierr_loc)
      call emit_i32('extras_callbacks', 'output', 'data_prof_ierr', '0', ierr_loc)
      ierr_loc = astero_extras_finish_step(s%id)
      call emit_i32('extras_callbacks', 'output', 'finish_step', '0', ierr_loc)
      call astero_extras_startup(s%id, .false., ierr_loc)
      call emit_i32('extras_callbacks', 'output', 'startup_ierr', '0', ierr_loc)
   end subroutine emit_def_extras_run_support_cases

end program gen_astero_r2_oracles
