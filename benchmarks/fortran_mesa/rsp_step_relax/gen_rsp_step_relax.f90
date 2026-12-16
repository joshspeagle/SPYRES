! SPDX-License-Identifier: GPL-3.0-or-later
!
! IEEE-754 binary64 hex and state-flag oracle driver for MESA 26.4.1 RSP
! split stepping (`star_evolve_step_part1`, `star_evolve_step_part2`,
! `star_pick_next_timestep`) and internal relax loops (`star_relax_num_steps`,
! `star_evolve_to_limit`, `star_relax_L_center`) on `rsp_BEP_x255`
! (Refs #1785, Refs #1786), linked against pristine `libstar.a`.
! Run once per `ORACLE_CASE` in a fresh process.
module rsp_step_relax_extras
   use star_def, only: star_info, star_ptr
   implicit none

contains

   subroutine noop_extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type(star_info), pointer :: s

      ierr = 0
      call star_ptr(id, s, ierr)
   end subroutine noop_extras_controls

end module rsp_step_relax_extras

program gen_rsp_step_relax
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp
   use math_lib, only: MATH_BACKEND
   use star_def, only: star_info, star_ptr, strlen, keep_going
   use star_lib, only: starlib_shutdown, star_evolve_step_part1, &
      star_evolve_step_part2, star_pick_next_timestep, star_relax_num_steps, &
      star_evolve_to_limit, star_relax_L_center
   use run_star_support, only: MESA_INLIST_RESOLVED, do_read_star_job, start_run1_star, &
      do_evolve_one_step, after_evolve_loop
   use rsp_step_relax_extras, only: noop_extras_controls
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str, case_env, append_env
   integer :: ierr, uo
   logical :: append_mode

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   call get_environment_variable('ORACLE_OUT', out_path)
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_rsp_step_relax.tsv'
   call get_environment_variable('ORACLE_CASE', case_env)
   if (len_trim(case_env) == 0) case_env = 'rsp_part1_part2_pick'
   call get_environment_variable('ORACLE_APPEND', append_env)
   append_mode = (trim(adjustl(append_env)) == '1')

   MESA_INLIST_RESOLVED = .true.
   call read_ver(mesa_dir, mesa_ver)

   if (append_mode) then
      open(newunit=uo, file=trim(out_path), status='old', position='append', action='write', iostat=ierr)
      if (ierr /= 0) stop 'failed to open output TSV for append'
   else
      open(newunit=uo, file=trim(out_path), status='replace', action='write', iostat=ierr)
      if (ierr /= 0) stop 'failed to open output TSV'
      write(uo, '(A)') '# SPYRES MESA 26.4.1 RSP split-step & internal-relax oracle vectors (#1785, #1786)'
      write(uo, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
      write(uo, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(uo, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
      write(uo, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
      write(uo, '(A)') '# compiler: ' // trim(f90_compiler_version())
      write(uo, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
      write(uo, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
         'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'
   end if

   select case (trim(case_env))
   case ('rsp_part1_part2_pick')
      call run_part1_part2_pick('rsp_part1_part2_pick')
   case ('rsp_relax_num_steps')
      call run_relax_num_steps('rsp_relax_num_steps')
   case ('rsp_relax_to_limit_no_restore')
      call run_relax_to_limit_no_restore('rsp_relax_to_limit_no_restore')
   case ('rsp_relax_l_center')
      call run_relax_l_center('rsp_relax_l_center')
   case default
      stop 'unknown ORACLE_CASE'
   end select

   close(uo)
   call starlib_shutdown()

contains

   subroutine write_inlist_file(fname)
      character(len=*), intent(in) :: fname
      integer :: ui, ios

      open(newunit=ui, file=trim(fname), status='replace', action='write', iostat=ios)
      if (ios /= 0) stop 'failed to write inlist'
      write(ui, '(A)') '&star_job'
      write(ui, '(A)') '   show_log_description_at_start = .false.'
      write(ui, '(A)') '   warn_run_star_extras = .false.'
      write(ui, '(A)') '   load_saved_photo = .true.'
      write(ui, '(A)') "   saved_photo_name = 'saved_photo'"
      write(ui, '(A)') '/'
      write(ui, '(A)') ''
      write(ui, '(A)') '&eos'
      write(ui, '(A)') '/'
      write(ui, '(A)') ''
      write(ui, '(A)') '&kap'
      write(ui, '(A)') '   Zbase = 0.01d0'
      write(ui, '(A)') '/'
      write(ui, '(A)') ''
      write(ui, '(A)') '&colors'
      write(ui, '(A)') '/'
      write(ui, '(A)') ''
      write(ui, '(A)') '&controls'
      write(ui, '(A)') '   photo_interval = 100000'
      write(ui, '(A)') '   profile_interval = 100000'
      write(ui, '(A)') '   history_interval = 100000'
      write(ui, '(A)') '   terminal_interval = 100000'
      write(ui, '(A)') '/'
      close(ui)
   end subroutine write_inlist_file

   subroutine start_bep_photo(inlist_fname, id, s)
      character(len=*), intent(in) :: inlist_fname
      integer, intent(out) :: id
      type(star_info), pointer, intent(out) :: s
      integer :: err
      logical :: restart
      character(len=strlen) :: restart_filename

      call write_inlist_file(inlist_fname)
      id = 0
      err = 0
      restart = .false.
      restart_filename = 'restart_photo'

      call do_read_star_job(inlist_fname, err)
      if (err /= 0) stop 'do_read_star_job failed'

      call start_run1_star( &
         .true., .true., .false., &
         id, restart, restart_filename, .false., .false., &
         noop_extras_controls, err, inlist_fname)
      if (err /= 0) stop 'start_run1_star failed'

      call star_ptr(id, s, err)
      if (err /= 0) stop 'star_ptr failed'
   end subroutine start_bep_photo

   subroutine emit_step_snapshot(cid, prefix, s, emit_old_mn)
      character(len=*), intent(in) :: cid, prefix
      type(star_info), pointer, intent(in) :: s
      logical, intent(in) :: emit_old_mn

      call emit_int(cid, 'out', trim(prefix) // 'model_number', s% model_number)
      ! `load_saved_photo` in MESA leaves `model_number_old = 0`, whereas SPYRES
      ! calls `save_old_values` after load (`job_init.rs`); `restore_at_end`
      ! right after load preserves that pre-existing difference.
      if (emit_old_mn) then
         call emit_int(cid, 'out', trim(prefix) // 'model_number_old', s% model_number_old)
      end if
      call emit_int(cid, 'out', trim(prefix) // 'doing_first_model_of_run', &
         merge(1, 0, s% doing_first_model_of_run))
      call emit_int(cid, 'out', trim(prefix) // 'why_tlim', s% why_Tlim)
      call emit_int(cid, 'out', trim(prefix) // 'phase_of_evolution', s% phase_of_evolution)
      call emit_real(cid, 'out', trim(prefix) // 'time', s% time)
      call emit_real(cid, 'out', trim(prefix) // 'time_old', s% time_old)
      call emit_real(cid, 'out', trim(prefix) // 'star_age', s% star_age)
      call emit_real(cid, 'out', trim(prefix) // 'dt', s% dt)
      call emit_real(cid, 'out', trim(prefix) // 'dt_next', s% dt_next)
      call emit_real(cid, 'out', trim(prefix) // 'rsp_dt', s% rsp_dt)
      call emit_real(cid, 'out', trim(prefix) // 'total_energy', s% total_energy)
      call emit_real(cid, 'out', trim(prefix) // 'total_energy_old', s% total_energy_old)
      call emit_real(cid, 'out', trim(prefix) // 'error_in_energy_conservation', &
         s% error_in_energy_conservation)
      call emit_real(cid, 'out', trim(prefix) // 'L_center', s% L_center)
      call emit_real(cid, 'out', trim(prefix) // 'r(1)', s% r(1))
      call emit_real(cid, 'out', trim(prefix) // 'v(1)', s% v(1))
      call emit_real(cid, 'out', trim(prefix) // 'L(1)', s% L(1))
      if (s% nz >= 75) then
         call emit_real(cid, 'out', trim(prefix) // 'RSP_Et(75)', s% RSP_Et(75))
         call emit_real(cid, 'out', trim(prefix) // 'max_RSP_Et', maxval(s% RSP_Et(1:s% nz)))
      end if
   end subroutine emit_step_snapshot

   subroutine run_part1_part2_pick(cid)
      character(len=*), intent(in) :: cid
      integer :: id, err, res
      type(star_info), pointer :: s

      call start_bep_photo('inlist_' // trim(cid), id, s)

      res = star_evolve_step_part1(id, .true.)
      if (res /= keep_going) stop 'step 1 part1 failed'
      res = star_evolve_step_part2(id, .true.)
      if (res /= keep_going) stop 'step 1 part2 failed'
      res = star_pick_next_timestep(id)
      if (res /= keep_going) stop 'step 1 pick_next_timestep failed'
      call emit_step_snapshot(cid, 's1_', s, .true.)

      res = star_evolve_step_part1(id, .true.)
      if (res /= keep_going) stop 'step 2 part1 failed'
      res = star_evolve_step_part2(id, .true.)
      if (res /= keep_going) stop 'step 2 part2 failed'
      res = star_pick_next_timestep(id)
      if (res /= keep_going) stop 'step 2 pick_next_timestep failed'
      call emit_step_snapshot(cid, 's2_', s, .true.)

      call after_evolve_loop(s% id, .true., err)
      if (err /= 0) stop 'after_evolve_loop failed'
   end subroutine run_part1_part2_pick

   subroutine run_relax_num_steps(cid)
      character(len=*), intent(in) :: cid
      integer :: id, err
      logical :: cont
      type(star_info), pointer :: s

      call start_bep_photo('inlist_' // trim(cid), id, s)

      err = 0
      call star_relax_num_steps(id, 2, -1.0_dp, err)
      if (err /= 0) stop 'star_relax_num_steps failed'
      call emit_step_snapshot(cid, 'rel_', s, .false.)

      cont = do_evolve_one_step(s, .false., err)
      if (err /= 0 .or. .not. cont) stop 'post relax_num_steps evolve failed'
      call emit_step_snapshot(cid, 'post_', s, .true.)

      call after_evolve_loop(s% id, .true., err)
      if (err /= 0) stop 'after_evolve_loop failed'
   end subroutine run_relax_num_steps

   subroutine run_relax_to_limit_no_restore(cid)
      character(len=*), intent(in) :: cid
      integer :: id, err
      logical :: cont
      type(star_info), pointer :: s

      call start_bep_photo('inlist_' // trim(cid), id, s)

      err = 0
      s% max_model_number = s% model_number + 2
      call star_evolve_to_limit(id, .false., err)
      if (err /= 0) stop 'star_evolve_to_limit failed'
      call emit_step_snapshot(cid, 'rel_', s, .true.)

      s% max_model_number = -1111
      cont = do_evolve_one_step(s, .false., err)
      if (err /= 0 .or. .not. cont) stop 'post relax_to_limit evolve failed'
      call emit_step_snapshot(cid, 'post_', s, .true.)

      call after_evolve_loop(s% id, .true., err)
      if (err /= 0) stop 'after_evolve_loop failed'
   end subroutine run_relax_to_limit_no_restore

   subroutine run_relax_l_center(cid)
      character(len=*), intent(in) :: cid
      integer :: id, err
      logical :: cont
      real(dp) :: target_l, dt_relax
      type(star_info), pointer :: s

      call start_bep_photo('inlist_' // trim(cid), id, s)

      cont = do_evolve_one_step(s, .false., err)
      if (err /= 0 .or. .not. cont) stop 'pre relax_L_center evolve failed'

      err = 0
      target_l = s% L_center * 1.1_dp
      dt_relax = s% dt_next
      call star_relax_L_center(id, target_l, 0.4_dp, dt_relax, err)
      if (err /= 0) stop 'star_relax_L_center failed'
      call emit_step_snapshot(cid, 'rel_', s, .true.)

      cont = do_evolve_one_step(s, .false., err)
      if (err /= 0 .or. .not. cont) stop 'post relax_L_center evolve failed'
      call emit_step_snapshot(cid, 'post_', s, .true.)

      call after_evolve_loop(s% id, .true., err)
      if (err /= 0) stop 'after_evolve_loop failed'
   end subroutine run_relax_l_center

   subroutine emit_real(cid, role, field, val)
      character(len=*), intent(in) :: cid, role, field
      real(dp), intent(in) :: val
      integer(int64) :: bits

      bits = transfer(val, 0_int64)
      write(uo, '(A,A,A,A,A,A,A,A,Z16.16,A,ES24.16E3)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         'val', char(9), bits, char(9), val
   end subroutine emit_real

   subroutine emit_int(cid, role, field, val)
      character(len=*), intent(in) :: cid, role, field
      integer, intent(in) :: val

      write(uo, '(A,A,A,A,A,A,A,A,A,A,I0)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         'int', char(9), '-', char(9), val
   end subroutine emit_int

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: uv, ios

      ver = '26.4.1'
      open(newunit=uv, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=ios)
      if (ios == 0) then
         read(uv, '(A)', iostat=ios) ver
         close(uv)
      end if
   end subroutine read_ver

end program gen_rsp_step_relax
