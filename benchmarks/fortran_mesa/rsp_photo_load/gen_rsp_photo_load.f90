! SPDX-License-Identifier: GPL-3.0-or-later
!
! IEEE-754 binary64 hex and state-flag oracle driver for MESA 26.4.1 non-restart
! `load_saved_photo` on `rsp_BEP_x255` (Refs #1784), linked against pristine
! `libstar.a` (`run_star_support::start_run1_star`, `do_evolve_one_step`,
! `after_evolve_loop`). Run once per `ORACLE_CASE` in a fresh process.
module rsp_photo_load_extras
   use star_def, only: star_info, star_ptr
   implicit none

   logical :: g_seen_restart = .false.
   logical :: g_startup_called = .false.

contains

   subroutine record_extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type(star_info), pointer :: s

      ierr = 0
      call star_ptr(id, s, ierr)
      if (ierr /= 0) return
      s% extras_startup => record_extras_startup
   end subroutine record_extras_controls

   subroutine record_extras_startup(id, restart, ierr)
      integer, intent(in) :: id
      logical, intent(in) :: restart
      integer, intent(out) :: ierr

      ierr = 0
      g_startup_called = .true.
      g_seen_restart = restart
   end subroutine record_extras_startup

end module rsp_photo_load_extras

program gen_rsp_photo_load
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp
   use math_lib, only: MATH_BACKEND
   use star_def, only: star_info, star_ptr, strlen
   use star_lib, only: starlib_shutdown
   use run_star_support, only: MESA_INLIST_RESOLVED, do_read_star_job, start_run1_star, &
      do_evolve_one_step, after_evolve_loop
   use rsp_photo_load_extras, only: g_seen_restart, g_startup_called, record_extras_controls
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
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_rsp_photo_load.tsv'
   call get_environment_variable('ORACLE_CASE', case_env)
   if (len_trim(case_env) == 0) case_env = 'rsp_load_step'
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
      write(uo, '(A)') '# SPYRES MESA 26.4.1 non-restart load_saved_photo oracle vectors (#1784)'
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
   case ('rsp_load_step')
      call run_case('rsp_load_step', .false., .false., 0.0_dp, .true.)
   case ('rsp_load_flag_off')
      call run_case('rsp_load_flag_off', .true., .false., 0.0_dp, .false.)
   case ('rsp_load_set_age')
      call run_case('rsp_load_set_age', .false., .true., 1.25_dp, .true.)
   case default
      stop 'unknown ORACLE_CASE'
   end select

   close(uo)
   call starlib_shutdown()

contains

   subroutine write_inlist_file(fname, toggle_rsp_off, set_age, init_age)
      character(len=*), intent(in) :: fname
      logical, intent(in) :: toggle_rsp_off, set_age
      real(dp), intent(in) :: init_age
      integer :: ui, ios

      open(newunit=ui, file=trim(fname), status='replace', action='write', iostat=ios)
      if (ios /= 0) stop 'failed to write inlist'
      write(ui, '(A)') '&star_job'
      write(ui, '(A)') '   show_log_description_at_start = .false.'
      write(ui, '(A)') '   warn_run_star_extras = .false.'
      write(ui, '(A)') '   load_saved_photo = .true.'
      write(ui, '(A)') "   saved_photo_name = 'saved_photo'"
      if (toggle_rsp_off) then
         write(ui, '(A)') '   change_initial_rsp_flag = .true.'
         write(ui, '(A)') '   new_rsp_flag = .false.'
      end if
      if (set_age) then
         write(ui, '(A)') '   set_initial_age = .true.'
         write(ui, '(A,ES24.16E3)') '   initial_age = ', init_age
      end if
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

   subroutine run_case(cid, toggle_rsp_off, set_age, init_age, take_step)
      character(len=*), intent(in) :: cid
      logical, intent(in) :: toggle_rsp_off, set_age, take_step
      real(dp), intent(in) :: init_age

      integer :: id, err
      logical :: restart, cont
      character(len=strlen) :: restart_filename, inlist_fname
      type(star_info), pointer :: s

      inlist_fname = 'inlist_' // trim(cid)
      call write_inlist_file(inlist_fname, toggle_rsp_off, set_age, init_age)

      id = 0
      err = 0
      restart = .false.
      restart_filename = 'restart_photo'
      g_seen_restart = .true.
      g_startup_called = .false.

      call do_read_star_job(inlist_fname, err)
      if (err /= 0) stop 'do_read_star_job failed'

      call start_run1_star( &
         .true., .true., .false., &
         id, restart, restart_filename, .false., .false., &
         record_extras_controls, err, inlist_fname)
      if (err /= 0) stop 'start_run1_star failed'
      if (.not. g_startup_called) stop 'extras_startup not invoked'

      call star_ptr(id, s, err)
      if (err /= 0) stop 'star_ptr failed'

      call emit_int(cid, 'out', 'extras_startup_restart', merge(1, 0, g_seen_restart))
      call emit_int(cid, 'out', 'doing_first_model_of_run', merge(1, 0, s% doing_first_model_of_run))
      call emit_int(cid, 'out', 'doing_first_model_after_restart', merge(1, 0, s% doing_first_model_after_restart))
      call emit_int(cid, 'out', 'rsp_flag', merge(1, 0, s% RSP_flag))
      call emit_int(cid, 'out', 'model_number', s% model_number)
      call emit_real(cid, 'out', 'time', s% time)
      call emit_real(cid, 'out', 'star_age', s% star_age)
      call emit_real(cid, 'out', 'r(1)', s% r(1))
      call emit_real(cid, 'out', 'v(1)', s% v(1))
      call emit_real(cid, 'out', 'L(1)', s% L(1))
      if (s% RSP_flag .and. s% nz >= 75) then
         call emit_real(cid, 'out', 'RSP_Et(75)', s% RSP_Et(75))
         call emit_real(cid, 'out', 'max_RSP_Et', maxval(s% RSP_Et(1:s% nz)))
      end if

      if (take_step) then
         cont = do_evolve_one_step(s, .false., err)
         if (err /= 0 .or. .not. cont) stop 'do_evolve_one_step failed'
         call emit_int(cid, 'out', 'post_doing_first_model_after_restart', &
            merge(1, 0, s% doing_first_model_after_restart))
         call emit_int(cid, 'out', 'post_model_number', s% model_number)
         call emit_real(cid, 'out', 'post_time', s% time)
         call emit_real(cid, 'out', 'post_star_age', s% star_age)
         call emit_real(cid, 'out', 'post_r(1)', s% r(1))
         call emit_real(cid, 'out', 'post_v(1)', s% v(1))
         call emit_real(cid, 'out', 'post_L(1)', s% L(1))
         if (s% RSP_flag .and. s% nz >= 75) then
            call emit_real(cid, 'out', 'post_RSP_Et(75)', s% RSP_Et(75))
            call emit_real(cid, 'out', 'post_max_RSP_Et', maxval(s% RSP_Et(1:s% nz)))
         end if
      end if

      call after_evolve_loop(s% id, .true., err)
      if (err /= 0) stop 'after_evolve_loop failed'
   end subroutine run_case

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

end program gen_rsp_photo_load
