! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 binary64 Z16.16 hex, integer, and string parity reference
! vectors against compiled MESA 26.4.1 (`libionization.a` + `CRMATH`) for
! Phase B Round 2-A wide-grid, loader, cache, and IEEE edge coverage (#1559).

program gen_ionization_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp, mesa_data_dir, arg_not_provided
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND
   use ionization_def
   use ionization_lib
   use ion_tables_eval
   use ion_tables_load
   use mod_ionization
   implicit none

   character(len=512) :: mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver
   character(len=512) :: orig_data_dir, compiler, fflags_str
   character(len=512) :: real_cache_dir, syn_data_dir, syn_cache_dir, fe56_syn_dir
   integer :: ierr, u
   real(dp) :: qnan, nnan, pinf, ninf, pzero, nzero, sub_pos, sub_neg, tiny_pos, tiny_neg, huge_pos, huge_neg

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_ionization_r2_oracles.tsv'
   end if
   if (command_argument_count() >= 2) then
      call get_command_argument(2, scratch_dir)
   else
      scratch_dir = 'build/scratch'
   end if

   compiler = compiler_version()
   qnan = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
   nnan = transfer(int(Z'FFF8000000000000', int64), 0.0_dp)
   pinf = transfer(int(Z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(Z'FFF0000000000000', int64), 0.0_dp)
   pzero = 0.0_dp
   nzero = transfer(int(Z'8000000000000000', int64), 0.0_dp)
   sub_pos = transfer(int(Z'0000000000000001', int64), 0.0_dp)
   sub_neg = transfer(int(Z'8000000000000001', int64), 0.0_dp)
   tiny_pos = 1.0d-308
   tiny_neg = -1.0d-308
   huge_pos = 1.0d308
   huge_neg = -1.0d308

   nullify(ion_tbl1, ion_logQs, ion_logTs, ion_tbl)
   nullify(fe_he_info% log_ne, fe_he_info% logT, fe_he_info% f1, fe_he_ptr)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   orig_data_dir = mesa_data_dir
   call math_init()
   call read_ver(mesa_dir, mesa_ver)

   real_cache_dir = trim(scratch_dir) // '/ion_cache'
   syn_data_dir = trim(scratch_dir) // '/ion_syn'
   syn_cache_dir = trim(scratch_dir) // '/ion_syn_cache'
   fe56_syn_dir = trim(scratch_dir) // '/fe56_syn'

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'

   write(u, '(A)') '# SPYRES MESA 26.4.1 R2 ionization parity oracle vectors (#1559, #1100)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag: 26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# compiler: ' // trim(compiler)
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(MATH_BACKEND)
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'kind	case_id	slot	ierr	int_val	str_val	hex_bits	decimal'

   call run_real_init_cache_passes(u)
   call run_synthetic_loader_and_cache_passes(u)
   call run_filename_passes(u)
   call run_wide_eval_and_edge_passes(u)
   call run_mod_ionization_passes(u)

   call reset_ion_tables_state()
   call reset_fe56_state()
   close(u)

contains

   subroutine read_ver(mdir, ver_str)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver_str
      integer :: uv, ios_v
      ver_str = 'r26.4.1'
      open(newunit=uv, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=ios_v)
      if (ios_v == 0) then
         read(uv, '(A)', iostat=ios_v) ver_str
         close(uv)
      end if
      if (len_trim(ver_str) == 0) ver_str = 'r26.4.1'
   end subroutine read_ver

   subroutine write_int_row(unit_no, kind, cid, slot, ierr_val, ival)
      integer, intent(in) :: unit_no, ierr_val, ival
      character(len=*), intent(in) :: kind, cid, slot
      character(len=32) :: s_ierr, s_int
      write(s_ierr, '(I0)') ierr_val
      write(s_int, '(I0)') ival
      write(unit_no, '(A)') trim(kind) // char(9) // trim(cid) // char(9) // &
         trim(slot) // char(9) // trim(s_ierr) // char(9) // trim(s_int) // &
         char(9) // '-' // char(9) // '0000000000000000' // char(9) // '0'
   end subroutine write_int_row

   subroutine write_str_row(unit_no, kind, cid, slot, ierr_val, sval)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: kind, cid, slot, sval
      character(len=32) :: s_ierr
      write(s_ierr, '(I0)') ierr_val
      write(unit_no, '(A)') trim(kind) // char(9) // trim(cid) // char(9) // &
         trim(slot) // char(9) // trim(s_ierr) // char(9) // '0' // &
         char(9) // trim(sval) // char(9) // '0000000000000000' // char(9) // '0'
   end subroutine write_str_row

   subroutine write_fp_row(unit_no, kind, cid, slot, ierr_val, x)
      integer, intent(in) :: unit_no, ierr_val
      character(len=*), intent(in) :: kind, cid, slot
      real(dp), intent(in) :: x
      integer(int64) :: bits
      character(len=32) :: s_ierr, hex_buf, dec_buf
      bits = transfer(x, 0_int64)
      write(s_ierr, '(I0)') ierr_val
      write(hex_buf, '(Z16.16)') bits
      write(dec_buf, '(ES24.16E3)') x
      write(unit_no, '(A)') trim(kind) // char(9) // trim(cid) // char(9) // &
         trim(slot) // char(9) // trim(s_ierr) // char(9) // '0' // &
         char(9) // '-' // char(9) // trim(hex_buf) // char(9) // trim(adjustl(dec_buf))
   end subroutine write_fp_row

   subroutine reset_ion_tables_state()
      if (associated(ion_tbl)) nullify(ion_tbl)
      if (associated(ion_tbl1)) then
         deallocate(ion_tbl1)
         nullify(ion_tbl1)
      end if
      if (associated(ion_logQs)) then
         deallocate(ion_logQs)
         nullify(ion_logQs)
      end if
      if (associated(ion_logTs)) then
         deallocate(ion_logTs)
         nullify(ion_logTs)
      end if
      ion_root_is_initialized = .false.
      ion_is_initialized = .false.
   end subroutine reset_ion_tables_state

   subroutine reset_fe56_state()
      if (associated(fe_he_ptr)) nullify(fe_he_ptr)
      if (associated(fe_he_info% log_ne)) then
         deallocate(fe_he_info% log_ne)
         nullify(fe_he_info% log_ne)
      end if
      if (associated(fe_he_info% logT)) then
         deallocate(fe_he_info% logT)
         nullify(fe_he_info% logT)
      end if
      if (associated(fe_he_info% f1)) then
         deallocate(fe_he_info% f1)
         nullify(fe_he_info% f1)
      end if
      fe_he_info% have_interpolation_info = .false.
      table_is_initialized = .false.
   end subroutine reset_fe56_state

   subroutine delete_ion_cache_files(prefix, z1_suf)
      character(len=*), intent(in) :: prefix, z1_suf
      integer :: iz, ix, uc, ios_d
      character(len=1024) :: fn, cf, tcf
      ion_file_prefix = prefix
      ion_Z1_suffix = z1_suf
      do iz = 1, num_ion_Zs
         do ix = 1, num_ion_Xs_for_Z(iz)
            call Get_ion_Table_Filenames(ion_Zs(iz), ion_Xs(ix), fn, cf, tcf)
            open(newunit=uc, file=trim(cf), status='old', iostat=ios_d)
            if (ios_d == 0) close(uc, status='delete')
         end do
      end do
   end subroutine delete_ion_cache_files

   subroutine init_and_load_real(use_c, ierr_out)
      logical, intent(in) :: use_c
      integer, intent(out) :: ierr_out
      call reset_ion_tables_state()
      call reset_fe56_state()
      mesa_data_dir = trim(orig_data_dir)
      call ionization_init('ion', '', real_cache_dir, use_c, ierr_out)
      if (ierr_out /= 0) stop 'ionization_init real failed'
      call Load_ion_Table(ierr_out)
      if (ierr_out /= 0) stop 'Load_ion_Table real failed'
   end subroutine init_and_load_real

   subroutine emit_real_pass_samples(unit_no, tag)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: tag
      integer :: iz, ix, iq, jt, v, c, ie, i
      real(dp) :: res(num_ion_vals)
      character(len=64) :: cid, slot
      integer, parameter :: q_idx(3) = [1, 88, 175]
      integer, parameter :: t_idx(3) = [1, 51, 102]
      integer, parameter :: v_idx(3) = [1, 15, 28]

      if (tag == 'nocache') then
         call write_int_row(unit_no, 'init_real', tag, 'ion_version', 0, ion_version)
         call write_int_row(unit_no, 'init_real', tag, 'num_logQs', 0, ion_num_logQs)
         call write_int_row(unit_no, 'init_real', tag, 'num_logTs', 0, ion_num_logTs)
         call write_fp_row(unit_no, 'init_real', tag, 'logQ_min', 0, ion_logQ_min)
         call write_fp_row(unit_no, 'init_real', tag, 'logQ_max', 0, ion_logQ_max)
         call write_fp_row(unit_no, 'init_real', tag, 'del_logQ', 0, ion_del_logQ)
         call write_fp_row(unit_no, 'init_real', tag, 'logT_min', 0, ion_logT_min)
         call write_fp_row(unit_no, 'init_real', tag, 'logT_max', 0, ion_logT_max)
         call write_fp_row(unit_no, 'init_real', tag, 'del_logT', 0, ion_del_logT)
      end if

      do iz = 1, num_ion_Zs
         do ix = 1, num_ion_Xs_for_Z(iz)
            iq = q_idx(mod(iz + ix, 3) + 1)
            jt = t_idx(mod(iz * 2 + ix, 3) + 1)
            v = v_idx(mod(iz + ix * 2, 3) + 1)
            if (iq <= ion_num_logQs .and. jt <= ion_num_logTs) then
               write(cid, '(A,I0,A,I0)') trim(tag) // '_z', iz, '_x', ix
               do c = 1, sz_per_ion_point
                  write(slot, '(A,I0,A,I0,A,I0,A,I0)') 'c', c, '_v', v, '_q', iq, '_t', jt
                  call write_fp_row(unit_no, 'init_real', cid, slot, 0, ion_tbl(c, v, iq, jt, ix, iz))
               end do
            end if
         end do
      end do

      res = 0.0_dp
      call eval_ionization(0.02_dp, 0.70_dp, arg_not_provided, -4.0_dp, arg_not_provided, 5.2_dp, res, ie)
      do i = 1, num_ion_vals
         write(slot, '(A,I0)') 'res_', i
         call write_fp_row(unit_no, 'init_real', trim(tag) // '_eval_solar', slot, ie, res(i))
      end do
   end subroutine emit_real_pass_samples

   subroutine run_real_init_cache_passes(unit_no)
      integer, intent(in) :: unit_no
      integer :: ie, ios_c, c, v, iq, jt
      real(dp), allocatable :: tbl_buf(:,:,:,:)
      character(len=1024) :: fn, cf, tcf
      character(len=64) :: slot

      call reset_ion_tables_state()
      call reset_fe56_state()
      mesa_data_dir = trim(orig_data_dir)
      ionization_cache_dir = trim(real_cache_dir)
      call delete_ion_cache_files('ion', '')

      call check_for_error_in_ion_data(0, 'ok')
      call write_int_row(unit_no, 'init_real', 'check_err_zero', 'status', 0, 0)

      call init_and_load_real(.false., ie)
      call emit_real_pass_samples(unit_no, 'nocache')

      call init_and_load_real(.true., ie)
      call emit_real_pass_samples(unit_no, 'cold')

      call init_and_load_real(.true., ie)
      call emit_real_pass_samples(unit_no, 'warm')

      ! Explicit Read_ion_Cache check on real cached ion_04z20x.bin
      allocate(tbl_buf(sz_per_ion_point, num_ion_vals, ion_num_logQs, ion_num_logTs))
      tbl_buf = 0.0_dp
      call Get_ion_Table_Filenames(ion_Zs(3), ion_Xs(2), fn, cf, tcf)
      call Read_ion_Cache(ion_Xs(2), ion_Zs(3), tbl_buf, cf, ios_c)
      call write_int_row(unit_no, 'init_real', 'read_cache_real', 'ios', ios_c, ios_c)
      iq = 88; jt = 51; v = 15
      do c = 1, sz_per_ion_point
         write(slot, '(A,I0)') 'c_', c
         call write_fp_row(unit_no, 'init_real', 'read_cache_real', slot, ios_c, tbl_buf(c, v, iq, jt))
      end do
      deallocate(tbl_buf)
   end subroutine run_real_init_cache_passes

   subroutine write_synthetic_dataset(prefix, z1_suf, with_bad)
      character(len=*), intent(in) :: prefix, z1_suf
      logical, intent(in) :: with_bad
      integer :: iz, ix, iq, jt, v, uf, nq, nt
      character(len=1024) :: fn, cf, tcf
      character(len=40) :: tok
      real(dp), parameter :: lqs(4) = [-4.0_dp, -2.0_dp, 0.0_dp, 2.0_dp]
      real(dp), parameter :: lts(4) = [3.0_dp, 4.0_dp, 5.0_dp, 6.0_dp]
      real(dp) :: val

      nq = 4; nt = 4
      ion_file_prefix = prefix
      ion_Z1_suffix = z1_suf
      do iz = 1, num_ion_Zs
         do ix = 1, num_ion_Xs_for_Z(iz)
            call Get_ion_Table_Filenames(ion_Zs(iz), ion_Xs(ix), fn, cf, tcf)
            open(newunit=uf, file=trim(fn), status='replace', action='write')
            write(uf, '(A)') 'synthetic ionization test table'
            write(uf, '(I4,2X,F6.2,2X,F6.2,2X,I3,3(2X,F6.2),2X,I3,3(2X,F6.2))') &
               49, ion_Xs(ix), ion_Zs(iz), nt, lts(1), lts(nt), 1.0_dp, nq, lqs(1), lqs(nq), 2.0_dp
            write(uf, '(A)') ''
            do iq = 1, nq
               write(uf, '(A)') 'logQ'
               write(uf, '(F6.2)') lqs(iq)
               write(uf, '(A)') 'logT vals'
               write(uf, '(A)') ''
               do jt = 1, nt
                  write(uf, '(F6.2)', advance='no') lts(jt)
                  do v = 1, num_ion_vals
                     if (with_bad .and. iz == 1 .and. ix == 1 .and. iq == 1 .and. jt == 1 .and. v == 2) then
                        tok = 'NaN'
                     else if (with_bad .and. iz == 1 .and. ix == 1 .and. iq == 2 .and. jt == 2 .and. v == 3) then
                        tok = 'Inf'
                     else if (with_bad .and. iz == 1 .and. ix == 1 .and. iq == 3 .and. jt == 3 .and. v == 4) then
                        tok = '-Inf'
                     else if (with_bad .and. iz == 5 .and. ix == 1 .and. iq == 2 .and. jt == 2 .and. v == 1) then
                        tok = '1.0D200'
                     else if (iq == 1 .and. jt == 1 .and. v == 1) then
                        tok = '-0.0'
                     else
                        ! Exact binary dyadic rationals (non-linear in iQ, jT) + D exponent notation
                        val = dble(iz) * 0.25_dp + dble(ix) * 0.125_dp + &
                              dble(iq * iq) * 0.125_dp + dble(jt * jt) * 0.0625_dp + &
                              dble(iq * jt) * 0.03125_dp + dble(v) * 0.015625_dp
                        write(tok, '(ES16.8E2)') val
                        if (index(tok, 'E') > 0) tok(index(tok, 'E'):index(tok, 'E')) = 'D'
                     end if
                     write(uf, '(1X,A)', advance='no') trim(adjustl(tok))
                  end do
                  write(uf, *)
               end do
               if (iq < nq) then
                  write(uf, *)
                  write(uf, *)
               end if
            end do
            close(uf)
         end do
      end do
   end subroutine write_synthetic_dataset

   subroutine run_one_synthetic_cfg(unit_no, tag, prefix, z1_suf, with_bad)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: tag, prefix, z1_suf
      logical, intent(in) :: with_bad
      integer :: ie, iz, ix, c, v, iq, jt, i
      real(dp) :: res(num_ion_vals)
      character(len=64) :: cid, slot

      call reset_ion_tables_state()
      mesa_data_dir = trim(syn_data_dir)
      ionization_cache_dir = trim(syn_cache_dir)
      call write_synthetic_dataset(prefix, z1_suf, with_bad)
      call delete_ion_cache_files(prefix, z1_suf)

      ! 1) nocache
      call reset_ion_tables_state()
      call ionization_init(prefix, z1_suf, syn_cache_dir, .false., ie)
      call Load_ion_Table(ie)
      call write_int_row(unit_no, 'loader_syn', trim(tag)//'_nocache', 'init_ierr', ie, ion_version)
      do iz = 1, num_ion_Zs
         do ix = 1, num_ion_Xs_for_Z(iz)
            iq = mod(iz + ix, 4) + 1
            jt = mod(iz * 3 + ix, 4) + 1
            v = mod(iz * 5 + ix, num_ion_vals) + 1
            write(cid, '(A,I0,A,I0)') trim(tag)//'_nocache_z', iz, '_x', ix
            do c = 1, sz_per_ion_point
               write(slot, '(A,I0,A,I0,A,I0,A,I0)') 'c', c, '_v', v, '_q', iq, '_t', jt
               call write_fp_row(unit_no, 'loader_syn', cid, slot, 0, ion_tbl(c, v, iq, jt, ix, iz))
            end do
         end do
      end do
      if (with_bad) then
         ! Emit sanitized NaN / Inf / 1e200 blocks completely
         do v = 1, 4
            do iq = 1, 4
               do jt = 1, 4
                  do c = 1, 4
                     write(slot, '(A,I0,A,I0,A,I0,A,I0)') 'c', c, '_v', v, '_q', iq, '_t', jt
                     call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_bad_z1_x1', slot, 0, &
                                       ion_tbl(c, v, iq, jt, 1, 1))
                  end do
               end do
            end do
         end do
         do iq = 1, 4
            do jt = 1, 4
               do c = 1, 4
                  write(slot, '(A,I0,A,I0,A,I0)') 'c', c, '_v1_q', iq, '_t', jt
                  call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_bad_z5_x1', slot, 0, &
                                    ion_tbl(c, 1, iq, jt, 1, 5))
               end do
            end do
         end do
      end if

      ! 2) cold cache write
      call reset_ion_tables_state()
      call ionization_init(prefix, z1_suf, syn_cache_dir, .true., ie)
      call Load_ion_Table(ie)
      call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_cold', 'z5_x1_c1', ie, ion_tbl(1, 1, 2, 2, 1, 5))
      call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_cold', 'z5_x1_c4', ie, ion_tbl(4, 1, 2, 2, 1, 5))

      ! 3) warm cache hit
      call reset_ion_tables_state()
      call ionization_init(prefix, z1_suf, syn_cache_dir, .true., ie)
      call Load_ion_Table(ie)
      call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_warm', 'z5_x1_c1', ie, ion_tbl(1, 1, 2, 2, 1, 5))
      call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_warm', 'z5_x1_c4', ie, ion_tbl(4, 1, 2, 2, 1, 5))

      res = 0.0_dp
      call eval_ionization(0.20_dp, 0.40_dp, arg_not_provided, -7.0_dp, arg_not_provided, 4.5_dp, res, ie)
      do i = 1, 4
         write(slot, '(A,I0)') 'res_', i
         call write_fp_row(unit_no, 'loader_syn', trim(tag)//'_eval', slot, ie, res(i))
      end do
   end subroutine run_one_synthetic_cfg

   subroutine run_synthetic_loader_and_cache_passes(unit_no)
      integer, intent(in) :: unit_no
      integer :: ie, ios_c, uc, uf, v, iq, jt, c
      real(dp) :: tbl_syn(4, num_ion_vals, 4, 4), tbl_make(4, num_ion_vals, 4, 4)
      character(len=1024) :: fn, cf, tcf, fn_off, cf_off, tcf_off
      character(len=64) :: slot

      call run_one_synthetic_cfg(unit_no, 'syn_empty', 'ion', '', .false.)
      call run_one_synthetic_cfg(unit_no, 'syn_co0', 'ion', '_CO_0', .false.)
      call run_one_synthetic_cfg(unit_no, 'syn_co1', 'ion', '_CO_1', .false.)
      call run_one_synthetic_cfg(unit_no, 'syn_cust', 'cust', '_alt', .false.)
      call run_one_synthetic_cfg(unit_no, 'syn_bad', 'bad', '', .true.)

      ! Direct Make_ion_Interpolation_Data test on 4x4 grid
      call reset_ion_tables_state()
      mesa_data_dir = trim(syn_data_dir)
      ionization_cache_dir = trim(syn_cache_dir)
      call Init_ion_tables('ion', '', .false., ie)
      tbl_make = 0.0_dp
      do v = 1, num_ion_vals
         do iq = 1, 4
            do jt = 1, 4
               tbl_make(1, v, iq, jt) = dble(v) * 0.125_dp + dble(iq * iq) * 0.25_dp + dble(jt * jt) * 0.0625_dp
            end do
         end do
      end do
      call Make_ion_Interpolation_Data(tbl_make, ie)
      call write_int_row(unit_no, 'make_spline', 'syn_4x4', 'info', ie, ie)
      do c = 1, 4
         write(slot, '(A,I0)') 'v3_q2_t3_c', c
         call write_fp_row(unit_no, 'make_spline', 'syn_4x4', slot, ie, tbl_make(c, 3, 2, 3))
      end do

      ! Direct Read_ion_Cache 1d-6 threshold tests on syn_empty cache ion_00z20x.bin
      call Get_ion_Table_Filenames(ion_Zs(1), ion_Xs(2), fn, cf, tcf)
      tbl_syn = 0.0_dp
      call Read_ion_Cache(0.2_dp, 0.0_dp, tbl_syn, cf, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'exact', 'ios', ios_c, ios_c)
      call write_fp_row(unit_no, 'cache_edge', 'exact', 'c2_v5', ios_c, tbl_syn(2, 5, 2, 2))

      call Read_ion_Cache(0.2_dp + 9.99999998d-7, 0.0_dp, tbl_syn, cf, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'within_1d6', 'ios', ios_c, ios_c)

      call Read_ion_Cache(0.2_dp + 1.000001d-6, 0.0_dp, tbl_syn, cf, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'outside_1d6_x', 'ios', ios_c, ios_c)

      call Read_ion_Cache(0.2_dp, 1.000001d-6, tbl_syn, cf, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'outside_1d6_z', 'ios', ios_c, ios_c)

      call Read_ion_Cache(0.2_dp, 0.0_dp, tbl_syn, trim(cf)//'.missing', ios_c)
      call write_int_row(unit_no, 'cache_edge', 'missing_file', 'ios_nonzero', merge(1, 0, ios_c /= 0), merge(1, 0, ios_c /= 0))

      ! Direct Load1_ion_Table header X_in = 0.2 + 5e-7 saved into cache (.bin writes X_in, not expected X!)
      fn_off = trim(syn_data_dir) // '/ionization_data/xoff_00z20x.data'
      cf_off = trim(syn_cache_dir) // '/xoff_00z20x.bin'
      tcf_off = trim(syn_cache_dir) // '/xoff_00z20x.bin.tmp'
      open(newunit=uc, file=trim(cf_off), status='old', iostat=ios_c)
      if (ios_c == 0) close(uc, status='delete')
      open(newunit=uf, file=trim(fn_off), status='replace', action='write')
      write(uf, '(A)') 'xoff synthetic table'
      write(uf, '(I4,2X,F12.7,2X,F6.2,2X,I3,3(2X,F6.2),2X,I3,3(2X,F6.2))') &
         49, 0.2000005_dp, 0.0_dp, 4, 3.0_dp, 6.0_dp, 1.0_dp, 4, -4.0_dp, 2.0_dp, 2.0_dp
      write(uf, '(A)') ''
      do iq = 1, 4
         write(uf, '(A)') 'logQ'; write(uf, '(F6.2)') -4.0_dp + 2.0_dp*dble(iq-1)
         write(uf, '(A)') 'logT vals'; write(uf, '(A)') ''
         do jt = 1, 4
            write(uf, '(F6.2)', advance='no') 3.0_dp + dble(jt-1)
            do v = 1, num_ion_vals
               write(uf, '(1X,F10.6)', advance='no') 0.5_dp + 0.0625_dp*dble(iq+jt+v)
            end do
            write(uf, *)
         end do
         if (iq < 4) then
            write(uf, *); write(uf, *)
         end if
      end do
      close(uf)

      tbl_syn = 0.0_dp
      call Load1_ion_Table(0.2_dp, 0.0_dp, tbl_syn, fn_off, cf_off, tcf_off, .true., ie)
      call write_int_row(unit_no, 'cache_edge', 'xoff_load1', 'info', ie, ie)
      call Read_ion_Cache(0.2_dp + 1.1d-6, 0.0_dp, tbl_syn, cf_off, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'xoff_hit_1p1e6', 'ios', ios_c, ios_c)
      call Read_ion_Cache(0.2_dp - 6.0d-7, 0.0_dp, tbl_syn, cf_off, ios_c)
      call write_int_row(unit_no, 'cache_edge', 'xoff_miss_m6e7', 'ios', ios_c, ios_c)

      ! Direct Load1_ion_Table::failed (truncated ASCII blocks return nonzero info cleanly)
      fn_off = trim(syn_data_dir) // '/ionization_data/trunc_mid.data'
      open(newunit=uf, file=trim(fn_off), status='replace', action='write')
      write(uf, '(A)') 'truncated mid Q block'
      write(uf, '(I4,2X,F6.2,2X,F6.2,2X,I3,3(2X,F6.2),2X,I3,3(2X,F6.2))') &
         49, 0.2_dp, 0.0_dp, 4, 3.0_dp, 6.0_dp, 1.0_dp, 4, -4.0_dp, 2.0_dp, 2.0_dp
      write(uf, '(A)') ''
      write(uf, '(A)') 'logQ'; write(uf, '(F6.2)') -4.0_dp
      write(uf, '(A)') 'logT vals'; write(uf, '(A)') ''
      write(uf, '(A)') ' 3.00 ' // repeat(' 0.5 ', num_ion_vals)
      close(uf)
      call Load1_ion_Table(0.2_dp, 0.0_dp, tbl_syn, fn_off, cf_off, tcf_off, .false., ie)
      call write_int_row(unit_no, 'loader_syn', 'load1_trunc_mid', 'failed_nonzero', ie, merge(1, 0, ie /= 0))

      fn_off = trim(syn_data_dir) // '/ionization_data/trunc_gap.data'
      open(newunit=uf, file=trim(fn_off), status='replace', action='write')
      write(uf, '(A)') 'truncated between Q blocks'
      write(uf, '(I4,2X,F6.2,2X,F6.2,2X,I3,3(2X,F6.2),2X,I3,3(2X,F6.2))') &
         49, 0.2_dp, 0.0_dp, 4, 3.0_dp, 6.0_dp, 1.0_dp, 4, -4.0_dp, 2.0_dp, 2.0_dp
      write(uf, '(A)') ''
      write(uf, '(A)') 'logQ'; write(uf, '(F6.2)') -4.0_dp
      write(uf, '(A)') 'logT vals'; write(uf, '(A)') ''
      do jt = 1, 4
         write(uf, '(F6.2,A)') 3.0_dp + dble(jt-1), repeat(' 0.5', num_ion_vals)
      end do
      close(uf)
      call Load1_ion_Table(0.2_dp, 0.0_dp, tbl_syn, fn_off, cf_off, tcf_off, .false., ie)
      call write_int_row(unit_no, 'loader_syn', 'load1_trunc_gap', 'failed_nonzero', ie, merge(1, 0, ie /= 0))
   end subroutine run_synthetic_loader_and_cache_passes

   subroutine run_filename_passes(unit_no)
      integer, intent(in) :: unit_no
      real(dp) :: vals(22)
      character(len=24) :: tags(22), sufs(3)
      character(len=1024) :: fn, cf, tcf, stem_d, stem_c
      integer :: i, k, p
      character(len=64) :: cid

      vals = [ninf, -1.0_dp, -0.05_dp, nzero, pzero, sub_pos, tiny_pos, 0.004_dp, &
              0.005_dp, 0.02_dp, 0.094_dp, 0.095_dp, 0.09998_dp, 0.099995_dp, &
              0.20_dp, 0.994_dp, 0.995_dp, 0.99998_dp, 0.999995_dp, 1.0_dp, pinf, qnan]
      tags = ['ninf  ', 'm1    ', 'm0p05 ', 'nzero ', 'pzero ', 'sub   ', 'tiny  ', '0p004 ', &
              '0p005 ', '0p02  ', '0p094 ', '0p095 ', '0p0998', '0p0999', &
              '0p20  ', '0p994 ', '0p995 ', '0p9998', '0p9999', '1p0   ', 'pinf  ', 'qnan  ']
      sufs = ['     ', '_CO_0', '_CO_1']

      mesa_data_dir = '/r2a_virtual_data'
      ionization_cache_dir = '/r2a_virtual_cache'
      ion_file_prefix = 'ion'

      do k = 1, 3
         ion_Z1_suffix = trim(sufs(k))
         do i = 1, 22
            call Get_ion_Table_Filenames(vals(i), vals(mod(i+5, 22)+1), fn, cf, tcf)
            p = index(fn, '/ionization_data/')
            stem_d = fn(p+17:)
            p = index(cf, '/', back=.true.)
            stem_c = cf(p+1:)
            write(cid, '(A,I0,A,A)') 's', k, '_', trim(tags(i))
            call write_str_row(unit_no, 'filenames', cid, 'data_stem', 0, stem_d)
            call write_str_row(unit_no, 'filenames', cid, 'cache_stem', 0, stem_c)
         end do
      end do
      mesa_data_dir = trim(orig_data_dir)
   end subroutine run_filename_passes

   subroutine run_wide_eval_and_edge_passes(unit_no)
      integer, intent(in) :: unit_no
      integer :: ie, i, iq, jt, iz, ix, v
      real(dp) :: q_probes(24), t_probes(24), lq, lq0, lq1, lt, lt0, lt1
      real(dp) :: res(num_ion_vals), z_vals(19), x_vals(14), r_edge(6)
      character(len=64) :: cid, slot

      call init_and_load_real(.false., ie)

      q_probes = [ion_logQ_min - 5.0_dp, ion_logQ_min - 1.0d-12, ion_logQ_min, &
                  ion_logQ_min + 0.5_dp * ion_del_logQ, ion_logQ_min + 100.0_dp * ion_del_logQ, &
                  ion_logQ_max - ion_del_logQ, ion_logQ_max, ion_logQ_max + 5.0_dp, &
                  pzero, nzero, sub_pos, sub_neg, tiny_pos, tiny_neg, huge_pos, huge_neg, &
                  ion_logQ_min + 2147483648.0_dp * ion_del_logQ, &
                  ion_logQ_min - 2147483648.0_dp * ion_del_logQ, &
                  pinf, ninf, qnan, nnan, -3.141592653589793_dp, 1.25_dp]
      t_probes = [ion_logT_min - 5.0_dp, ion_logT_min - 1.0d-12, ion_logT_min, &
                  ion_logT_min + 0.5_dp * ion_del_logT, ion_logT_min + 150.0_dp * ion_del_logT, &
                  ion_logT_max - ion_del_logT, ion_logT_max, ion_logT_max + 5.0_dp, &
                  pzero, nzero, sub_pos, sub_neg, tiny_pos, tiny_neg, huge_pos, huge_neg, &
                  ion_logT_min + 2147483648.0_dp * ion_del_logT, &
                  ion_logT_min - 2147483648.0_dp * ion_del_logT, &
                  pinf, ninf, qnan, nnan, 4.123456789012345_dp, 7.65_dp]

      do i = 1, 24
         lq = q_probes(i)
         call Locate_logQ(lq, iq, lq0, lq1, ie)
         write(cid, '(A,I0)') 'lq_', i
         call write_int_row(unit_no, 'locate_q', cid, 'iq', ie, iq)
         call write_fp_row(unit_no, 'locate_q', cid, 'clamped', ie, lq)
         call write_fp_row(unit_no, 'locate_q', cid, 'q0', ie, lq0)
         call write_fp_row(unit_no, 'locate_q', cid, 'q1', ie, lq1)

         lt = t_probes(i)
         call Locate_logT(lt, jt, lt0, lt1, ie)
         write(cid, '(A,I0)') 'lt_', i
         call write_int_row(unit_no, 'locate_t', cid, 'it', ie, jt)
         call write_fp_row(unit_no, 'locate_t', cid, 'clamped', ie, lt)
         call write_fp_row(unit_no, 'locate_t', cid, 't0', ie, lt0)
         call write_fp_row(unit_no, 'locate_t', cid, 't1', ie, lt1)
      end do

      ! Do_ion_Interpolations edge probes on (ix=2, iz=3)
      call emit_do_interp_case(unit_no, 'interior', 45, 50, &
         ion_logQs(45) + 0.37_dp*ion_del_logQ, ion_logTs(50) + 0.61_dp*ion_del_logT)
      call emit_do_interp_case(unit_no, 'corner_lo', 1, 1, ion_logQs(1), ion_logTs(1))
      call emit_do_interp_case(unit_no, 'corner_hi', ion_num_logQs-1, ion_num_logTs-1, &
         ion_logQs(ion_num_logQs), ion_logTs(ion_num_logTs))
      call emit_do_interp_case(unit_no, 'extrap_lo', 1, 1, ion_logQs(1) - 1.5_dp, ion_logTs(1) - 0.8_dp)
      call emit_do_interp_case(unit_no, 'nzero_xy', 60, 60, nzero, nzero)
      call emit_do_interp_case(unit_no, 'sub_xy', 60, 60, sub_pos, sub_neg)
      call emit_do_interp_case(unit_no, 'tiny_xy', 60, 60, tiny_pos, tiny_neg)
      call emit_do_interp_case(unit_no, 'pinf_x', 60, 60, pinf, ion_logTs(60))
      call emit_do_interp_case(unit_no, 'ninf_y', 60, 60, ion_logQs(60), ninf)
      call emit_do_interp_case(unit_no, 'qnan_x', 60, 60, qnan, ion_logTs(60))
      call emit_do_interp_case(unit_no, 'nnan_y', 60, 60, ion_logQs(60), nnan)

      ! Get_ion_XTable_Results wide + edge probes
      do iz = 1, num_ion_Zs
         ix = num_ion_Xs_for_Z(iz)
         res = 0.0_dp
         call Get_ion_XTable_Results(ix, iz, 0.0_dp, -6.5_dp, 0.0_dp, 5.1_dp, res, ie)
         write(cid, '(A,I0,A,I0)') 'xt_z', iz, '_x', ix
         do v = 1, num_ion_vals, 4
            write(slot, '(A,I0)') 'v_', v
            call write_fp_row(unit_no, 'xtable_edge', cid, slot, ie, res(v))
         end do
      end do
      res = 0.0_dp
      call Get_ion_XTable_Results(1, 2, 0.0_dp, nzero, 0.0_dp, sub_pos, res, ie)
      call write_fp_row(unit_no, 'xtable_edge', 'nzero_sub', 'v_1', ie, res(1))
      call write_fp_row(unit_no, 'xtable_edge', 'nzero_sub', 'v_28', ie, res(28))
      call Get_ion_XTable_Results(1, 2, 0.0_dp, pinf, 0.0_dp, ninf, res, ie)
      call write_fp_row(unit_no, 'xtable_edge', 'inf_axes', 'v_1', ie, res(1))
      call Get_ion_XTable_Results(1, 2, 0.0_dp, qnan, 0.0_dp, 5.0_dp, res, ie)
      call write_fp_row(unit_no, 'xtable_edge', 'qnan_axis', 'v_1', ie, res(1))

      ! Get_ion_for_X across all 5 Z indices + edge X (NOTE: only pass NaN X to iz=5 where num_Xs == 1!)
      x_vals = [ninf, -1.0_dp, nzero, pzero, sub_pos, tiny_pos, 9.0d-7, 1.1d-6, 0.2_dp, 0.35_dp, 0.7_dp, 0.99_dp, 1.5_dp, pinf]
      do iz = 1, num_ion_Zs
         do i = 1, 14
            res = 0.0_dp
            call Get_ion_for_X(iz, x_vals(i), 0.0_dp, -5.0_dp, 0.0_dp, 5.4_dp, res, ie)
            write(cid, '(A,I0,A,I0)') 'fx_z', iz, '_k', i
            call write_fp_row(unit_no, 'for_x_edge', cid, 'v_1', ie, res(1))
            call write_fp_row(unit_no, 'for_x_edge', cid, 'v_12', ie, res(12))
            call write_fp_row(unit_no, 'for_x_edge', cid, 'v_21', ie, res(21))
         end do
      end do
      res = 0.0_dp
      call Get_ion_for_X(5, qnan, 0.0_dp, -5.0_dp, 0.0_dp, 5.4_dp, res, ie)
      call write_fp_row(unit_no, 'for_x_edge', 'fx_z5_qnan', 'v_1', ie, res(1))

      ! Get_ion_ZResults + do_interp2 across all 5 Z regimes + edges
      z_vals = [ninf, -0.05_dp, nzero, pzero, sub_pos, tiny_pos, 9.0d-7, 0.015_dp, 0.02_dp, 0.039_dp, &
                0.04_dp, 0.12_dp, 0.20_dp, 0.60_dp, 0.999998_dp, 1.0_dp, pinf, qnan, nnan]
      do i = 1, 19
         res = 0.0_dp
         call Get_ion_ZResults(z_vals(i), 0.30_dp, 0.0_dp, -4.5_dp, 0.0_dp, 5.3_dp, res, ie)
         write(cid, '(A,I0)') 'zr_', i
         call write_fp_row(unit_no, 'z_edge', cid, 'v_1', ie, res(1))
         call write_fp_row(unit_no, 'z_edge', cid, 'v_15', ie, res(15))
         call write_fp_row(unit_no, 'z_edge', cid, 'v_28', ie, res(28))
      end do

      ! eval_ionization / Get_ion_Results wide grid + edges + precedence
      call emit_eval_case(unit_no, 'pair_both', 0.02_dp, 0.70_dp, 1.0d-4, -4.0_dp, 1.0d5, 5.0_dp)
      call emit_eval_case(unit_no, 'pair_unused_bad', 0.02_dp, 0.70_dp, 1.0d-4, qnan, 1.0d5, pinf)
      call emit_eval_case(unit_no, 'pair_lin_only', 0.04_dp, 0.50_dp, 1.0d-6, arg_not_provided, 3.0d5, arg_not_provided)
      call emit_eval_case(unit_no, 'pair_log_only', 0.20_dp, 0.40_dp, arg_not_provided, -3.5_dp, arg_not_provided, 5.5_dp)
      call emit_eval_case(unit_no, 'subnormal_rt', 0.02_dp, 0.70_dp, sub_pos, arg_not_provided, sub_pos, arg_not_provided)
      call emit_eval_case(unit_no, 'tiny_rt', 0.02_dp, 0.70_dp, tiny_pos, arg_not_provided, tiny_pos, arg_not_provided)
      call emit_eval_case(unit_no, 'huge_rt', 0.02_dp, 0.70_dp, huge_pos, arg_not_provided, huge_pos, arg_not_provided)
      call emit_eval_case(unit_no, 'x_tiny_clamp', 0.02_dp, 1.0d-21, 1.0d-4, arg_not_provided, 1.0d5, arg_not_provided)
      call emit_eval_case(unit_no, 'z_neg_clamp', -1.0_dp, nzero, 1.0d-4, arg_not_provided, 1.0d5, arg_not_provided)
      call emit_eval_case(unit_no, 'err_x_nan', qnan, 0.70_dp, 1.0d-4, -4.0_dp, 1.0d5, 5.0_dp)
      call emit_eval_case(unit_no, 'err_z_inf', pinf, 0.70_dp, 1.0d-4, -4.0_dp, 1.0d5, 5.0_dp)
      call emit_eval_case(unit_no, 'err_t_missing', 0.02_dp, 0.70_dp, arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided)
      call emit_eval_case(unit_no, 'err_rho_missing', 0.02_dp, 0.70_dp, arg_not_provided, arg_not_provided, 1.0d5, 5.0_dp)
      call emit_eval_case(unit_no, 'err_t_nzero', 0.02_dp, 0.70_dp, 1.0d-4, -4.0_dp, nzero, arg_not_provided)
      call emit_eval_case(unit_no, 'err_logt_underflow', 0.02_dp, 0.70_dp, 1.0d-4, -4.0_dp, arg_not_provided, -350.0_dp)
      call emit_eval_case(unit_no, 'err_rho_pinf', 0.02_dp, 0.70_dp, pinf, -4.0_dp, 1.0d5, 5.0_dp)
      call emit_eval_case(unit_no, 'err_logrho_ovf', 0.02_dp, 0.70_dp, arg_not_provided, 400.0_dp, 1.0d5, 5.0_dp)
   end subroutine run_wide_eval_and_edge_passes

   subroutine emit_do_interp_case(unit_no, cid, iq, jt, xget, yget)
      integer, intent(in) :: unit_no, iq, jt
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: xget, yget
      real(dp) :: res(num_ion_vals)
      integer :: ie, v
      character(len=16) :: slot
      res = 0.0_dp
      call Do_ion_Interpolations( &
         ion_num_logQs, ion_logQs, ion_num_logTs, ion_logTs, &
         ion_tbl(:, :, :, :, 2, 3), &
         iq, jt, ion_logQs(iq), xget, ion_logQs(iq+1), &
         ion_logTs(jt), yget, ion_logTs(jt+1), res, ie)
      do v = 1, num_ion_vals, 9
         write(slot, '(A,I0)') 'v_', v
         call write_fp_row(unit_no, 'do_interp_edge', cid, slot, ie, res(v))
      end do
   end subroutine emit_do_interp_case

   subroutine emit_eval_case(unit_no, cid, z, x, r, lr, t, lt)
      integer, intent(in) :: unit_no
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: z, x, r, lr, t, lt
      real(dp) :: res(num_ion_vals)
      integer :: ie, v
      character(len=16) :: slot
      res = 0.0_dp
      call eval_ionization(z, x, r, lr, t, lt, res, ie)
      call write_int_row(unit_no, 'eval_edge', cid, 'ierr', ie, ie)
      if (ie == 0) then
         do v = 1, num_ion_vals, 3
            write(slot, '(A,I0)') 'v_', v
            call write_fp_row(unit_no, 'eval_edge', cid, slot, ie, res(v))
         end do
      end if
   end subroutine emit_eval_case

   subroutine run_mod_ionization_passes(unit_no)
      integer, intent(in) :: unit_no
      real(dp) :: chi, c0, c1, c2, zf
      integer :: i, j, ie, uf
      real(dp) :: a_in(10), z_in(10), t_in(10), lt_in(10), r_in(10), lr_in(10)
      real(dp) :: ec(10), e0(10), e1(10), e2(10), ez1(10), ez2(10)
      real(dp) :: fne(14), flt(14)
      character(len=64) :: cid
      character(len=1024) :: dpath

      ! chi_info physical + edge inputs
      a_in = [1.0_dp, 4.0_dp, 12.0_dp, 56.0_dp, 16.0_dp, 12.0_dp, 12.0_dp, 12.0_dp, 12.0_dp, 12.0_dp]
      z_in = [1.0_dp, 2.0_dp,  6.0_dp, 26.0_dp,  8.0_dp,  6.0_dp,  6.0_dp,  6.0_dp,  6.0_dp,  6.0_dp]
      t_in = [1.0d5, 1.0d6, 5.0d6, 2.0d7, pzero, sub_pos, tiny_pos, huge_pos, pinf, qnan]
      lt_in= [5.0_dp, 6.0_dp, 6.69897_dp, 7.30103_dp, nzero, -323.3_dp, -308.0_dp, 308.0_dp, pinf, qnan]
      r_in = [1.0d-4, 1.0d-1, 1.0_dp, 1.0d3, pzero, sub_pos, tiny_pos, huge_pos, pinf, nnan]
      lr_in= [-4.0_dp, -1.0_dp, 0.0_dp, 3.0_dp, nzero, -323.3_dp, -308.0_dp, 308.0_dp, ninf, nnan]

      do i = 1, 10
         call chi_info(a_in(i), z_in(i), t_in(i), lt_in(i), r_in(i), lr_in(i), chi, c0, c1, c2)
         write(cid, '(A,I0)') 'ci_', i
         call write_fp_row(unit_no, 'chi_info', cid, 'chi', 0, chi)
         call write_fp_row(unit_no, 'chi_info', cid, 'c0',  0, c0)
         call write_fp_row(unit_no, 'chi_info', cid, 'c1',  0, c1)
         call write_fp_row(unit_no, 'chi_info', cid, 'c2',  0, c2)
      end do

      ! chi_effective physical + -0/+0 minsd tie + subnormal/tiny/huge/Inf/NaN
      ec  = [10.0_dp, 10.0_dp, 5.0_dp, nzero, pzero, sub_pos, tiny_pos, huge_pos, pinf, qnan]
      e0  = [ 2.0_dp,  2.0_dp, 1.0_dp, pzero, pzero, sub_pos, tiny_pos, 1.0_dp,   1.0_dp, 1.0_dp]
      e1  = [ 0.5_dp, 50.0_dp, 0.0_dp, -1.0_dp, 1.0_dp, sub_pos, 1.0_dp, 1.0_dp, pinf, qnan]
      e2  = [ 8.0_dp,  1.0_dp, 0.0_dp,  1.0_dp, 1.0_dp, sub_pos, 1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]
      ez1 = [ 6.0_dp,  6.0_dp, 6.0_dp,  6.0_dp, 6.0_dp,  6.0_dp, 6.0_dp, 6.0_dp, 6.0_dp, 6.0_dp]
      ez2 = [ 2.0_dp,  2.0_dp, 2.0_dp,  nzero,  2.0_dp,  2.0_dp, 2.0_dp, 2.0_dp, 2.0_dp, 2.0_dp]
      do i = 1, 10
         zf = chi_effective(ec(i), e0(i), e1(i), e2(i), ez1(i), ez2(i))
         write(cid, '(A,I0)') 'ce_', i
         call write_fp_row(unit_no, 'chi_eff', cid, 'val', 0, zf)
      end do

      ! Real MESA 26.4.1 z_fe56_he4 (NO NaN passed to Fortran interp_evbicub_db / herm2xy_db)
      call reset_fe56_state()
      mesa_data_dir = trim(orig_data_dir)
      fne = [24.0_dp, 26.0_dp, 28.0_dp, 24.0_dp - 3.9d-7, 24.0_dp - 4.1d-7, 31.0_dp + 3.9d-7, 31.0_dp + 4.1d-7, &
             nzero, pzero, sub_pos, tiny_pos, huge_pos, pinf, ninf]
      flt = [ 6.5_dp,  6.5_dp,  7.5_dp,  6.0_dp - 3.9d-7,  6.0_dp - 4.1d-7,  8.0_dp + 3.9d-7,  8.0_dp + 4.1d-7, &
             nzero, pzero, sub_pos, tiny_pos, huge_pos, pinf, ninf]
      do i = 1, 14
         zf = eval_charge_of_Fe56_in_He4(fne(i), flt(i), ie)
         write(cid, '(A,I0)') 'fe_real_', i
         call write_fp_row(unit_no, 'fe56_real', cid, 'eval_lib', ie, zf)
         zf = charge_of_Fe56_in_He4(fne(i), flt(i), ie)
         call write_fp_row(unit_no, 'fe56_real', cid, 'charge_mod', ie, zf)
      end do
      call write_fp_row(unit_no, 'fe56_real', 'bounds', 'ne_min', 0, fe_he_info% log_ne(1))
      call write_fp_row(unit_no, 'fe56_real', 'bounds', 'ne_max', 0, fe_he_info% log_ne(fe_he_info% num_log_ne))
      call write_fp_row(unit_no, 'fe56_real', 'bounds', 'lt_min', 0, fe_he_info% logT(1))
      call write_fp_row(unit_no, 'fe56_real', 'bounds', 'lt_max', 0, fe_he_info% logT(fe_he_info% num_logT))

      ! Synthetic 105x30 fe56_he4 dataset loaded from scratch/fe56_syn
      dpath = trim(fe56_syn_dir) // '/ionization_data/log_ne_fe56_he4.data'
      open(newunit=uf, file=trim(dpath), status='replace', action='write')
      do i = 1, 105
         write(uf, '(F10.5)') 22.0_dp + 0.125_dp * dble(i - 1)
      end do
      close(uf)

      dpath = trim(fe56_syn_dir) // '/ionization_data/logT_fe56_he4.data'
      open(newunit=uf, file=trim(dpath), status='replace', action='write')
      do i = 1, 30
         write(uf, '(F10.5)') 5.0_dp + 0.125_dp * dble(i - 1)
      end do
      close(uf)

      dpath = trim(fe56_syn_dir) // '/ionization_data/z_fe56_he4.data'
      open(newunit=uf, file=trim(dpath), status='replace', action='write')
      do j = 1, 30
         do i = 1, 105
            write(uf, '(1X,F12.6)', advance='no') &
               1.0_dp + 0.0625_dp * dble(i - 1) + 0.125_dp * dble(j - 1) + 0.015625_dp * dble(mod(i * j, 7))
         end do
         write(uf, *)
      end do
      close(uf)

      call reset_fe56_state()
      mesa_data_dir = trim(fe56_syn_dir)
      do i = 1, 6
         zf = charge_of_Fe56_in_He4(22.0_dp + 1.5_dp * dble(i), 5.0_dp + 0.45_dp * dble(i), ie)
         write(cid, '(A,I0)') 'fe_syn_', i
         call write_fp_row(unit_no, 'fe56_syn', cid, 'z', ie, zf)
      end do
      zf = charge_of_Fe56_in_He4(22.0_dp, 5.0_dp, ie)
      call write_fp_row(unit_no, 'fe56_syn', 'fe_syn_corner_lo', 'z', ie, zf)
      zf = charge_of_Fe56_in_He4(21.5_dp, 5.0_dp, ie)
      call write_int_row(unit_no, 'fe56_syn', 'fe_syn_oob', 'ierr', ie, ie)
      mesa_data_dir = trim(orig_data_dir)
   end subroutine run_mod_ionization_passes

end program gen_ionization_r2_oracles
