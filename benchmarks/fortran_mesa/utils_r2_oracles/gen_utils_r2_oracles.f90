! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 Round-2 reference oracles from compiled `libutils.a` (#1530).
!
! Covers every applicable routine of `utils`:
!   1. `utils_dict` (16): AVL rotations (LL/RR/LR/RL), direct `insert_node`,
!      unhashed + hashed `find_key_entry`, `dict_hashkey`, tight `do_enter_hash`
!      collisions/wrap-around, `do_integer_dict_map` (full & early abort),
!      `do_get_dict_entries`, `do_integer_dict_{define,create_hash,lookup}`,
!      `size_integer_dict`, plus empty-dict & >50-byte key edge cases.
!   2. `utils_idict` (16): same full AVL/hash/map/lookup/entries coverage.
!   3. `utils_nan_{sp,dp,qp}` (24) + `utils_lib` wrappers (`is_bad_num`,
!      `is_bad_real`, `is_bad_quad`, `set_to_NaN`, `fill_with_NaNs{,_2D,_3D,_4D}`):
!      all 0D..4D setters (default, .true., .false.) and wide IEEE-754 edge
!      grids (+-0, +-subnormal, +-tiny, +-huge, +-Inf, sNaN, qNaN, -NaN, #1325).
!   4. `token`, `split_line`, `strip`, `StrUpCase`, `StrLowCase`, `switch_str`,
!      `remove_underbars`: stream buffering, CRLF/CR/LF, quotes, `!`, `&`, tabs,
!      truncation, trailing blanks, 256-byte boundary.
!   5. `utils_system` (`mkdir_p`, `mv`, `cp`, `is_dir`, `f_c_string` via callers)
!      and `utils_lib` (`mkdir`, `mv`, `mv::error`, `cp_file`, `cp_file::error`,
!      `folder_exists`), plus `get_mesasdk_version` and `utils_OMP_{GET,SET}_*`.

module utils_r2_callbacks
   use utils_def, only: maxlen_key_string
   implicit none
   integer :: cb_unit = -1
   character(len=32) :: cb_case = ''
   integer :: cb_seq = 0
   integer :: cb_limit = -1
   integer :: cb_stop_code = 0
   integer :: cb_last_val = 0
   integer :: cb_last_k1 = 0
   integer :: cb_last_k2 = 0
   character(len=maxlen_key_string) :: cb_last_key = ''
contains
   subroutine bytes_to_hex(s, hex_out)
      character(len=*), intent(in) :: s
      character(len=*), intent(out) :: hex_out
      integer :: i, b, hi, lo, n
      character(len=16), parameter :: H = '0123456789ABCDEF'
      hex_out = ''
      n = len(s)
      if (n == 0) then
         hex_out = '-'
         return
      end if
      do i = 1, n
         b = iachar(s(i:i))
         hi = b / 16 + 1
         lo = mod(b, 16) + 1
         hex_out(2*i-1:2*i) = H(hi:hi) // H(lo:lo)
      end do
   end subroutine bytes_to_hex

   subroutine dict_map_cb(key, value, ierr)
      character(len=*), intent(in) :: key
      integer, intent(in) :: value
      integer, intent(out) :: ierr
      character(len=256) :: khex
      integer :: n
      cb_seq = cb_seq + 1
      cb_last_val = value
      cb_last_key = key
      if (cb_limit > 0 .and. cb_seq >= cb_limit) then
         ierr = cb_stop_code
         return
      end if
      ierr = 0
      if (cb_limit <= 0) then
         n = len_trim(key)
         call bytes_to_hex(key(1:n), khex)
         write(cb_unit, '(A,A,A,A,I0,A,I0,A,A)') &
            'dict_map_full', char(9), trim(cb_case), char(9), cb_seq, char(9), value, char(9), trim(khex)
      end if
   end subroutine dict_map_cb

   subroutine idict_map_cb(key1, key2, value, ierr)
      integer, intent(in) :: key1, key2, value
      integer, intent(out) :: ierr
      cb_seq = cb_seq + 1
      cb_last_k1 = key1
      cb_last_k2 = key2
      cb_last_val = value
      if (cb_limit > 0 .and. cb_seq >= cb_limit) then
         ierr = cb_stop_code
         return
      end if
      ierr = 0
      if (cb_limit <= 0) then
         write(cb_unit, '(A,A,A,A,I0,A,I0,A,I0,A,I0)') &
            'idict_map_full', char(9), trim(cb_case), char(9), cb_seq, char(9), key1, char(9), key2, char(9), value
      end if
   end subroutine idict_map_cb
end module utils_r2_callbacks

program gen_utils_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int32, int64, compiler_version
   use const_def, only: dp, sp, qp
   use utils_def
   use utils_lib
   use utils_nan
   use utils_system, only: c_mkdir_p => mkdir_p, c_mv => mv, c_cp => cp, c_is_dir => is_dir
   use utils_r2_callbacks
   implicit none

   character(len=64) :: mode, arg2, arg3, arg4
   character(len=512) :: out_path, mesa_dir, sdk_ver, mesa_ver
   integer :: nargs, unit_out, ios

   nargs = command_argument_count()
   mode = 'main'
   if (nargs >= 1) call get_command_argument(1, mode)

   select case (trim(mode))
   case ('main')
      out_path = 'mesa_26_4_1_utils_r2_oracles.tsv'
      if (nargs >= 2) call get_command_argument(2, out_path)
      call get_environment_variable('MESA_DIR', mesa_dir)
      call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
      if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
      call read_mesa_version(mesa_dir, mesa_ver)

      open(newunit=unit_out, file=trim(out_path), status='replace', action='write', iostat=ios)
      if (ios /= 0) stop 'Failed to open utils_r2 oracle TSV'

      write(unit_out, '(A)') '# MESA 26.4.1 Utils Round-2 Grid Oracles (#1530)'
      write(unit_out, '(A)') '# mesa_version: ' // trim(mesa_ver)
      write(unit_out, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
      write(unit_out, '(A)') '# math_backend: CRMATH'
      write(unit_out, '(A)') '# compiler: ' // trim(compiler_version())
      write(unit_out, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
      write(unit_out, '(A)') '# Row schemas: dict_*, idict_*, nan_sp_*, nan_dp_*, nan_qp_*, token_*, split_line, strip, str_case, switch_str, remove_underbars, sys_*, sdk_ver, omp_threads'

      call emit_dict_avl_suite(unit_out)
      call emit_idict_avl_suite(unit_out)
      call emit_nan_sp_suite(unit_out)
      call emit_nan_dp_suite(unit_out)
      call emit_nan_qp_suite(unit_out)
      call emit_token_suite(unit_out)
      call emit_string_suite(unit_out)
      call emit_sys_suite(unit_out)
      call emit_omp_suite(unit_out)

      close(unit_out)

   case ('sdk')
      if (nargs < 3) stop 'usage: sdk <case_id> <out_path>'
      call get_command_argument(2, arg2)
      call get_command_argument(3, out_path)
      open(newunit=unit_out, file=trim(out_path), position='append', action='write', iostat=ios)
      if (ios /= 0) stop 'Failed to open TSV for sdk append'
      call emit_sdk_one(unit_out, trim(arg2))
      close(unit_out)

   case ('err_mkdir')
      call mkdir('build/fs_sandbox/reg_file/child')

   case ('err_mv')
      call mv('build/fs_sandbox/does_not_exist.txt', 'build/fs_sandbox/mv_err_out.txt')

   case ('err_cp_src')
      call cp_file('build/fs_sandbox/does_not_exist.txt', 'build/fs_sandbox/cp_err_out.txt')

   case ('err_cp_dest')
      call cp_file('build/fs_sandbox/src.txt', 'build/fs_sandbox/no_such_dir/cp_err_out.txt', .false.)

   case ('record_err')
      if (nargs < 5) stop 'usage: record_err <case_id> <rc> <log_path> <out_path>'
      call get_command_argument(2, arg2)
      call get_command_argument(3, arg3)
      call get_command_argument(4, arg4)
      call get_command_argument(5, out_path)
      open(newunit=unit_out, file=trim(out_path), position='append', action='write', iostat=ios)
      if (ios /= 0) stop 'Failed to open TSV for err append'
      call append_error_row(unit_out, trim(arg2), trim(arg3), trim(arg4))
      close(unit_out)

   case default
      stop 'unknown mode'
   end select

contains

   subroutine read_mesa_version(dir, ver)
      character(len=*), intent(in) :: dir
      character(len=*), intent(out) :: ver
      integer :: fu, st
      ver = 'r26.4.1'
      if (len_trim(dir) == 0) return
      open(newunit=fu, file=trim(dir)//'/data/version_number', status='old', action='read', iostat=st)
      if (st == 0) then
         read(fu, '(A)', iostat=st) ver
         close(fu)
         if (len_trim(ver) == 0) ver = 'r26.4.1'
      end if
   end subroutine read_mesa_version

   ! -------------------------------------------------------------------------
   ! Section 1: utils_dict full AVL + APHash + map + lookup coverage
   ! -------------------------------------------------------------------------
   subroutine emit_dict_avl_suite(u)
      use utils_dict, only: dict_hashkey, do_enter_hash, do_get_dict_entries, &
         do_integer_dict_create_hash, do_integer_dict_define, &
         do_integer_dict_lookup, do_integer_dict_map, find_key_entry, &
         insert_node, size_integer_dict, do_integer_dict_free
      integer, intent(in) :: u
      character(len=64) :: hkeys(16)
      integer :: hsizes(6), nh, nk, i, j, slot, ierr, val, collisions, step
      character(len=1024) :: hexbuf, khex
      type(integer_dict), pointer :: d, found_node, raw_node
      type(hash_entry), pointer :: tight_hash(:)
      logical :: dup

      ! 1a. Direct dict_hashkey grid
      hkeys(1)  = ''
      hkeys(2)  = '   '
      hkeys(3)  = 'a'
      hkeys(4)  = 'b'
      hkeys(5)  = 'ab'
      hkeys(6)  = 'ba'
      hkeys(7)  = 'he4'
      hkeys(8)  = 'he4   '
      hkeys(9)  = 'he4' // achar(9)
      hkeys(10) = repeat('k', 50)
      hkeys(11) = repeat('k', 55)
      hkeys(12) = '!~' // achar(1) // achar(127)
      hkeys(13) = 'Zebra'
      hkeys(14) = 'alpha'
      hkeys(15) = 'k1'
      hkeys(16) = 'k2'
      hsizes = [1, 4, 7, 16, 64, 1024]
      nk = 16; nh = 6
      do j = 1, nh
         do i = 1, nk
            slot = dict_hashkey(hkeys(i), hsizes(j))
            call bytes_to_hex(trim(hkeys(i)), hexbuf)
            write(u, '(A,A,A,I0,A,I0,A,A,A,I0)') &
               'dict_hash', char(9), 'hk_', i, char(9), hsizes(j), char(9), trim(hexbuf), char(9), slot
         end do
      end do

      ! 1b. Empty dict direct calls (find_key_entry, do_integer_dict_map, size_integer_dict)
      nullify(d)
      call find_key_entry(d, 'anything', found_node)
      write(u, '(A,A,A,A,L1,A,I0,A,A)') &
         'dict_unhashed', char(9), 'empty', char(9), associated(found_node), char(9), 0, char(9), '616E797468696E67'
      cb_unit = u; cb_case = 'empty'; cb_seq = 0; cb_limit = -1
      call do_integer_dict_map(d, dict_map_cb, ierr)
      write(u, '(A,A,A,A,I0,A,I0)') &
         'dict_empty_info', char(9), 'empty', char(9), size_integer_dict(d), char(9), ierr

      ! 1c. Four explicit AVL rotation topologies + direct insert_node + tight do_enter_hash
      call run_dict_case(u, 'rot_ll', [character(len=16) :: 'a', 'b', 'c', 'd', 'e', 'f', 'g'], 7, &
         [character(len=16) :: 'a', 'd', 'g', 'aa', 'dd', 'zz'], 6)
      call run_dict_case(u, 'rot_rr', [character(len=16) :: 'g', 'f', 'e', 'd', 'c', 'b', 'a'], 7, &
         [character(len=16) :: 'a', 'd', 'g', 'aa', 'dd', 'zz'], 6)
      call run_dict_case(u, 'rot_lr', [character(len=16) :: 'a', 'c', 'b', 'd', 'f', 'e', 'g', 'z', 'm'], 9, &
         [character(len=16) :: 'b', 'e', 'm', 'x', ' '], 5)
      call run_dict_case(u, 'rot_rl', [character(len=16) :: 'z', 'x', 'y', 'w', 'u', 'v', 'k', 'a', 'e'], 9, &
         [character(len=16) :: 'y', 'v', 'k', 'b', 'zz'], 5)

      ! 1d. Direct insert_node (new + duplicate) + tight hash (hash_size = cnt) wrap-around collisions
      nullify(d)
      step = 0
      do i = 1, 8
         step = step + 1
         allocate(raw_node)
         write(raw_node% key, '(A,I0)') 'node_', i
         raw_node% value = i * 10
         raw_node% height = 1
         nullify(raw_node% left, raw_node% right, raw_node% hash)
         dup = .false.
         if (.not. associated(d)) then
            d => raw_node
         else
            call insert_node(raw_node, d, dup)
         end if
         write(hexbuf, '(A,I0)') 'node_', i
         call bytes_to_hex(trim(hexbuf), khex)
         write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,A)') &
            'dict_step', char(9), 'direct_ins', char(9), step, char(9), 'ins', char(9), dup, char(9), 0, char(9), i * 10, char(9), trim(khex)
      end do
      ! Duplicate via direct insert_node
      step = step + 1
      allocate(raw_node)
      raw_node% key = 'node_4'
      raw_node% value = 999
      raw_node% height = 1
      nullify(raw_node% left, raw_node% right, raw_node% hash)
      dup = .false.
      call insert_node(raw_node, d, dup)
      call bytes_to_hex('node_4', khex)
      write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,A)') &
         'dict_step', char(9), 'direct_ins', char(9), step, char(9), 'ins', char(9), dup, char(9), 0, char(9), 999, char(9), trim(khex)

      ! Tight hash table of exact size = 8 to force collisions and wrap-around
      allocate(tight_hash(8))
      do i = 1, 8
         nullify(tight_hash(i)% ptr)
      end do
      collisions = 0
      call do_enter_hash(d, tight_hash, 8, collisions)
      write(u, '(A,A,A,A,I0,A,I0)') &
         'dict_enter_hash', char(9), 'direct_ins', char(9), 8, char(9), collisions
      deallocate(tight_hash)

      ! Verify lookup on direct_ins via find_key_entry after create_hash
      call do_integer_dict_create_hash(d, ierr)
      call do_integer_dict_lookup(d, 'node_4', val, ierr)
      call bytes_to_hex('node_4', khex)
      write(u, '(A,A,A,A,L1,A,I0,A,A)') &
         'dict_hashed', char(9), 'direct_ins', char(9), ierr == 0, char(9), val, char(9), trim(khex)
      call do_integer_dict_free(d)

      nullify(d)
      call integer_dict_define(d, 'wrap_k1', 111, ierr)
      call integer_dict_define(d, 'wrap_k2', 222, ierr)
      call integer_dict_define(d, 'wrap_k1', 333, ierr)
      call do_integer_dict_lookup(d, 'wrap_k1', val, ierr)
      call bytes_to_hex('wrap_k1', khex)
      write(u, '(A,A,A,A,L1,A,I0,A,A)') &
         'dict_unhashed', char(9), 'wrap_def', char(9), ierr == 0, char(9), val, char(9), trim(khex)
      call do_integer_dict_free(d)
   end subroutine emit_dict_avl_suite

   subroutine run_dict_case(u, cid, ins_keys, nins, probe_keys, nprobe)
      use utils_dict, only: do_enter_hash, do_get_dict_entries, &
         do_integer_dict_create_hash, do_integer_dict_define, &
         do_integer_dict_lookup, do_integer_dict_map, find_key_entry, &
         size_integer_dict, do_integer_dict_free
      integer, intent(in) :: u, nins, nprobe
      character(len=*), intent(in) :: cid
      character(len=16), intent(in) :: ins_keys(nins), probe_keys(nprobe)
      type(integer_dict), pointer :: d, node
      character(len=maxlen_key_string), pointer :: ekeys(:)
      integer, pointer :: evals(:)
      character(len=256) :: khex
      integer :: i, ierr, val, sz, n
      logical :: dup

      nullify(d)
      do i = 1, nins
         call do_integer_dict_define(d, trim(ins_keys(i)), i * 100, dup, ierr)
         call bytes_to_hex(trim(ins_keys(i)), khex)
         write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,A)') &
            'dict_step', char(9), trim(cid), char(9), i, char(9), 'def', char(9), dup, char(9), ierr, char(9), i * 100, char(9), trim(khex)
      end do

      ! Unhashed lookup via find_key_entry
      do i = 1, nprobe
         call find_key_entry(d, trim(probe_keys(i)), node)
         val = 0
         if (associated(node)) val = node% value
         call bytes_to_hex(trim(probe_keys(i)), khex)
         write(u, '(A,A,A,A,L1,A,I0,A,A)') &
            'dict_unhashed', char(9), trim(cid), char(9), associated(node), char(9), val, char(9), trim(khex)
      end do

      ! Map full and early stop
      cb_unit = u; cb_case = cid; cb_seq = 0; cb_limit = -1
      call do_integer_dict_map(d, dict_map_cb, ierr)

      cb_unit = u; cb_case = cid; cb_seq = 0; cb_limit = 3; cb_stop_code = 77
      cb_last_val = 0; cb_last_key = ''
      call do_integer_dict_map(d, dict_map_cb, ierr)
      n = len_trim(cb_last_key)
      call bytes_to_hex(cb_last_key(1:n), khex)
      write(u, '(A,A,A,A,I0,A,I0,A,I0,A,I0,A,A)') &
         'dict_map_stop', char(9), trim(cid), char(9), 3, char(9), ierr, char(9), cb_seq, char(9), cb_last_val, char(9), trim(khex)
      cb_limit = -1

      ! Entries & size
      sz = size_integer_dict(d)
      allocate(ekeys(sz), evals(sz))
      call do_get_dict_entries(d, ekeys, evals)
      do i = 1, sz
         n = len_trim(ekeys(i))
         call bytes_to_hex(ekeys(i)(1:n), khex)
         write(u, '(A,A,A,A,I0,A,I0,A,A)') &
            'dict_entries', char(9), trim(cid), char(9), i, char(9), evals(i), char(9), trim(khex)
      end do
      deallocate(ekeys, evals)

      ! Hash & hashed lookup
      call do_integer_dict_create_hash(d, ierr)
      if (ierr /= 0) stop 'run_dict_case create_hash failed'
      do i = 1, nprobe
         call find_key_entry(d, trim(probe_keys(i)), node)
         call do_integer_dict_lookup(d, trim(probe_keys(i)), val, ierr)
         if (associated(node) .neqv. (ierr == 0)) stop 'find_key_entry vs lookup mismatch'
         call bytes_to_hex(trim(probe_keys(i)), khex)
         write(u, '(A,A,A,A,L1,A,I0,A,A)') &
            'dict_hashed', char(9), trim(cid), char(9), associated(node), char(9), val, char(9), trim(khex)
      end do
      call do_integer_dict_free(d)
   end subroutine run_dict_case

   ! -------------------------------------------------------------------------
   ! Section 2: utils_idict full AVL + APHash + map + lookup coverage
   ! -------------------------------------------------------------------------
   subroutine emit_idict_avl_suite(u)
      use utils_idict, only: idict_hashkey, do_enter_hash, do_get_idict_entries, &
         do_integer_idict_create_hash, do_integer_idict_define, &
         do_integer_idict_lookup, do_integer_idict_map, find_key1_key2_entry, &
         insert_node, size_integer_idict, do_integer_idict_free
      integer, intent(in) :: u
      integer :: hk1(14), hk2(14), hsizes(5), i, j, slot, ierr, val, collisions, step
      type(integer_idict), pointer :: id, found_node, raw_node
      type(ihash_entry), pointer :: tight_hash(:)
      logical :: dup

      hk1 = [0, 0, 1, -1, -51, 196, 1547, 592, -2147483647, 2147483647, 2147483647, 1, 2, 2]
      hk2 = [0, 1, 0, -1, 885, 48, 974, 8, 2147483647, -2147483647, 2147483647, 2, 1, 2]
      hsizes = [1, 4, 7, 16, 64]
      do j = 1, 5
         do i = 1, 14
            slot = idict_hashkey(hk1(i), hk2(i), hsizes(j))
            write(u, '(A,A,A,I0,A,I0,A,I0,A,I0,A,I0)') &
               'idict_hash', char(9), 'ihk_', i, char(9), hsizes(j), char(9), hk1(i), char(9), hk2(i), char(9), slot
         end do
      end do

      ! Empty idict direct calls
      nullify(id)
      call find_key1_key2_entry(id, 1, 2, found_node)
      write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0)') &
         'idict_unhashed', char(9), 'empty', char(9), associated(found_node), char(9), 1, char(9), 2, char(9), 0
      cb_unit = u; cb_case = 'empty'; cb_seq = 0; cb_limit = -1
      call do_integer_idict_map(id, idict_map_cb, ierr)
      write(u, '(A,A,A,A,I0,A,I0)') &
         'idict_empty_info', char(9), 'empty', char(9), size_integer_idict(id), char(9), ierr

      ! Four AVL rotation topologies
      call run_idict_case(u, 'rot_ll', [1,1,1,2,3,4,5], [1,2,3,0,0,0,0], 7, &
         [1,2,5,0,9], [1,0,0,0,9], 5)
      call run_idict_case(u, 'rot_rr', [5,4,3,2,1,1,1], [0,0,0,0,3,2,1], 7, &
         [1,3,5,0,9], [2,0,0,0,9], 5)
      call run_idict_case(u, 'rot_lr', [1,3,2,4,6,5,7,9,8], [0,0,0,0,0,0,0,0,0], 9, &
         [2,5,8,0,10], [0,0,0,0,0], 5)
      call run_idict_case(u, 'rot_rl', [10,5,7,4,1,2,0,0,0], [0,0,0,0,0,0,3,1,2], 9, &
         [7,2,0,6,99], [0,0,2,0,99], 5)

      ! Direct insert_node (new + duplicate) + tight do_enter_hash (hash_size = 8)
      nullify(id)
      step = 0
      do i = 1, 8
         step = step + 1
         allocate(raw_node)
         raw_node% key1 = i * 3
         raw_node% key2 = -i
         raw_node% value = i * 11
         raw_node% height = 1
         nullify(raw_node% left, raw_node% right, raw_node% hash)
         dup = .false.
         if (.not. associated(id)) then
            id => raw_node
         else
            call insert_node(raw_node, id, dup)
         end if
         write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,I0,A,I0)') &
            'idict_step', char(9), 'direct_ins', char(9), step, char(9), 'ins', char(9), dup, char(9), 0, char(9), i*3, char(9), -i, char(9), i*11
      end do
      step = step + 1
      allocate(raw_node)
      raw_node% key1 = 12; raw_node% key2 = -4; raw_node% value = 888; raw_node% height = 1
      nullify(raw_node% left, raw_node% right, raw_node% hash)
      dup = .false.
      call insert_node(raw_node, id, dup)
      write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,I0,A,I0)') &
         'idict_step', char(9), 'direct_ins', char(9), step, char(9), 'ins', char(9), dup, char(9), 0, char(9), 12, char(9), -4, char(9), 888

      allocate(tight_hash(8))
      do i = 1, 8
         nullify(tight_hash(i)% ptr)
      end do
      collisions = 0
      call do_enter_hash(id, tight_hash, 8, collisions)
      write(u, '(A,A,A,A,I0,A,I0)') &
         'idict_enter_hash', char(9), 'direct_ins', char(9), 8, char(9), collisions
      deallocate(tight_hash)

      call do_integer_idict_create_hash(id, ierr)
      call do_integer_idict_lookup(id, 12, -4, val, ierr)
      write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0)') &
         'idict_hashed', char(9), 'direct_ins', char(9), ierr == 0, char(9), 12, char(9), -4, char(9), val
      call do_integer_idict_free(id)
      nullify(id)

      call integer_idict_define(id, 7, 14, 111, ierr)
      call integer_idict_define(id, 8, 16, 222, ierr)
      call integer_idict_define(id, 7, 14, 333, ierr)
      call do_integer_idict_lookup(id, 7, 14, val, ierr)
      write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0)') &
         'idict_unhashed', char(9), 'wrap_def', char(9), ierr == 0, char(9), 7, char(9), 14, char(9), val
      call do_integer_idict_free(id)
      nullify(id)
   end subroutine emit_idict_avl_suite

   subroutine run_idict_case(u, cid, k1s, k2s, nins, pk1, pk2, nprobe)
      use utils_idict, only: do_get_idict_entries, do_integer_idict_create_hash, &
         do_integer_idict_define, do_integer_idict_lookup, do_integer_idict_map, &
         find_key1_key2_entry, size_integer_idict, do_integer_idict_free
      integer, intent(in) :: u, nins, nprobe, k1s(nins), k2s(nins), pk1(nprobe), pk2(nprobe)
      character(len=*), intent(in) :: cid
      type(integer_idict), pointer :: id, node
      integer, pointer :: ek1(:), ek2(:), evals(:)
      integer :: i, ierr, val, sz
      logical :: dup

      nullify(id)
      do i = 1, nins
         call do_integer_idict_define(id, k1s(i), k2s(i), i * 10, dup, ierr)
         write(u, '(A,A,A,A,I0,A,A,A,L1,A,I0,A,I0,A,I0,A,I0)') &
            'idict_step', char(9), trim(cid), char(9), i, char(9), 'def', char(9), dup, char(9), ierr, char(9), k1s(i), char(9), k2s(i), char(9), i * 10
      end do

      do i = 1, nprobe
         call find_key1_key2_entry(id, pk1(i), pk2(i), node)
         val = 0
         if (associated(node)) val = node% value
         write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0)') &
            'idict_unhashed', char(9), trim(cid), char(9), associated(node), char(9), pk1(i), char(9), pk2(i), char(9), val
      end do

      cb_unit = u; cb_case = cid; cb_seq = 0; cb_limit = -1
      call do_integer_idict_map(id, idict_map_cb, ierr)

      cb_unit = u; cb_case = cid; cb_seq = 0; cb_limit = 3; cb_stop_code = -7
      cb_last_k1 = 0; cb_last_k2 = 0; cb_last_val = 0
      call do_integer_idict_map(id, idict_map_cb, ierr)
      write(u, '(A,A,A,A,I0,A,I0,A,I0,A,I0,A,I0,A,I0)') &
         'idict_map_stop', char(9), trim(cid), char(9), 3, char(9), ierr, char(9), cb_seq, char(9), cb_last_k1, char(9), cb_last_k2, char(9), cb_last_val
      cb_limit = -1

      sz = size_integer_idict(id)
      allocate(ek1(sz), ek2(sz), evals(sz))
      call do_get_idict_entries(id, ek1, ek2, evals)
      do i = 1, sz
         write(u, '(A,A,A,A,I0,A,I0,A,I0,A,I0)') &
            'idict_entries', char(9), trim(cid), char(9), i, char(9), ek1(i), char(9), ek2(i), char(9), evals(i)
      end do
      deallocate(ek1, ek2, evals)

      call do_integer_idict_create_hash(id, ierr)
      if (ierr /= 0) stop 'run_idict_case create_hash failed'
      do i = 1, nprobe
         call find_key1_key2_entry(id, pk1(i), pk2(i), node)
         call do_integer_idict_lookup(id, pk1(i), pk2(i), val, ierr)
         if (associated(node) .neqv. (ierr == 0)) stop 'idict find vs lookup mismatch'
         write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0)') &
            'idict_hashed', char(9), trim(cid), char(9), associated(node), char(9), pk1(i), char(9), pk2(i), char(9), val
      end do
      call do_integer_idict_free(id)
      nullify(id)
   end subroutine run_idict_case

   ! -------------------------------------------------------------------------
   ! Section 3a: utils_nan_sp + is_bad_real
   ! -------------------------------------------------------------------------
   subroutine emit_nan_sp_suite(u)
      integer, intent(in) :: u
      integer(int32) :: vals(18), xb
      real(sp) :: x, s0, a1(3), a2(2, 3), a3(2, 2, 2), a4(2, 2, 2, 2)
      integer :: i, j, k, l, idx
      logical :: b_bad, b_real, b_nan, b_sig, b_qui, b_inf

      vals = [ &
         int(Z'00000000', int32), int(Z'80000000', int32), &
         int(Z'00000001', int32), int(Z'80000001', int32), &
         int(Z'00800000', int32), int(Z'80800000', int32), &
         int(Z'3F800000', int32), int(Z'BF800000', int32), &
         int(Z'7F7FFFFF', int32), int(Z'FF7FFFFF', int32), &
         int(Z'7F800000', int32), int(Z'FF800000', int32), &
         int(Z'7F800001', int32), int(Z'FF800001', int32), &
         int(Z'7FC00001', int32), int(Z'FFC00001', int32), &
         int(Z'7FC00000', int32), int(Z'7FA00000', int32)  &
      ]
      do i = 1, 18
         xb = vals(i)
         x = transfer(xb, 0.0_sp)
         b_bad = is_bad(x)
         b_real = is_bad_real(x)
         b_nan = is_nan(x)
         b_sig = is_nan(x, .true.)
         b_qui = is_nan(x, .false.)
         b_inf = is_inf(x)
         write(u, '(A,A,A,I0,A,Z8.8,6(A,L1))') &
            'nan_sp_pred', char(9), 'sp_', i, char(9), xb, &
            char(9), b_bad, char(9), b_real, char(9), b_nan, char(9), b_sig, char(9), b_qui, char(9), b_inf
      end do

      do i = 1, 3
         select case (i)
         case (1)
            call set_nan(s0)
            call set_nan(a1)
            call set_nan(a2)
            call set_nan(a3)
            call set_nan(a4)
            call emit_sp_set(u, 'default', s0, a1, a2, a3, a4)
         case (2)
            call set_nan(s0, .true.)
            call set_nan(a1, .true.)
            call set_nan(a2, .true.)
            call set_nan(a3, .true.)
            call set_nan(a4, .true.)
            call emit_sp_set(u, 'true', s0, a1, a2, a3, a4)
         case (3)
            call set_nan(s0, .false.)
            call set_nan(a1, .false.)
            call set_nan(a2, .false.)
            call set_nan(a3, .false.)
            call set_nan(a4, .false.)
            call emit_sp_set(u, 'false', s0, a1, a2, a3, a4)
         end select
      end do
   end subroutine emit_nan_sp_suite

   subroutine emit_sp_set(u, smode, s0, a1, a2, a3, a4)
      integer, intent(in) :: u
      character(len=*), intent(in) :: smode
      real(sp), intent(in) :: s0, a1(3), a2(2,3), a3(2,2,2), a4(2,2,2,2)
      integer :: i, j, k, l, idx
      write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z8.8)') 'nan_sp_set', char(9), 'sp_0d_'//trim(smode), char(9), 0, char(9), trim(smode), char(9), 1, char(9), transfer(s0, 0_int32)
      do i = 1, 3
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z8.8)') 'nan_sp_set', char(9), 'sp_1d_'//trim(smode), char(9), 1, char(9), trim(smode), char(9), i, char(9), transfer(a1(i), 0_int32)
      end do
      idx = 0
      do i = 1, 2
         do j = 1, 3
            idx = idx + 1
            write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z8.8)') 'nan_sp_set', char(9), 'sp_2d_'//trim(smode), char(9), 2, char(9), trim(smode), char(9), idx, char(9), transfer(a2(i,j), 0_int32)
         end do
      end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2
         idx = idx + 1
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z8.8)') 'nan_sp_set', char(9), 'sp_3d_'//trim(smode), char(9), 3, char(9), trim(smode), char(9), idx, char(9), transfer(a3(i,j,k), 0_int32)
      end do; end do; end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2; do l = 1, 2
         idx = idx + 1
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z8.8)') 'nan_sp_set', char(9), 'sp_4d_'//trim(smode), char(9), 4, char(9), trim(smode), char(9), idx, char(9), transfer(a4(i,j,k,l), 0_int32)
      end do; end do; end do; end do
   end subroutine emit_sp_set

   ! -------------------------------------------------------------------------
   ! Section 3b: utils_nan_dp + fill_with_NaNs{,_2D,_3D,_4D} + is_bad_num + set_to_NaN
   ! -------------------------------------------------------------------------
   subroutine emit_nan_dp_suite(u)
      integer, intent(in) :: u
      integer(int64) :: vals(18), xb
      real(dp) :: x, s0, a1(3), a2(2, 3), a3(2, 2, 2), a4(2, 2, 2, 2)
      integer :: i
      logical :: b_bad, b_num, b_nan, b_sig, b_qui, b_inf

      vals = [ &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'0000000000000001', int64), int(Z'8000000000000001', int64), &
         int(Z'0010000000000000', int64), int(Z'8010000000000000', int64), &
         int(Z'3FF0000000000000', int64), int(Z'BFF0000000000000', int64), &
         int(Z'7FEFFFFFFFFFFFFF', int64), int(Z'FFEFFFFFFFFFFFFF', int64), &
         int(Z'7FF0000000000000', int64), int(Z'FFF0000000000000', int64), &
         int(Z'7FF0000000000001', int64), int(Z'FFF0000000000001', int64), &
         int(Z'7FF8000000000001', int64), int(Z'FFF8000000000001', int64), &
         int(Z'7FF8000000000000', int64), int(Z'7FF4000000000000', int64)  &
      ]
      do i = 1, 18
         xb = vals(i)
         x = transfer(xb, 0.0_dp)
         b_bad = is_bad(x)
         b_num = is_bad_num(x)
         b_nan = is_nan(x)
         b_sig = is_nan(x, .true.)
         b_qui = is_nan(x, .false.)
         b_inf = is_inf(x)
         write(u, '(A,A,A,I0,A,Z16.16,6(A,L1))') &
            'nan_dp_pred', char(9), 'dp_', i, char(9), xb, &
            char(9), b_bad, char(9), b_num, char(9), b_nan, char(9), b_sig, char(9), b_qui, char(9), b_inf
      end do

      call set_nan(s0); call set_nan(a1); call set_nan(a2); call set_nan(a3); call set_nan(a4)
      call emit_dp_set(u, 'default', s0, a1, a2, a3, a4)
      call set_nan(s0, .true.); call set_nan(a1, .true.); call set_nan(a2, .true.); call set_nan(a3, .true.); call set_nan(a4, .true.)
      call emit_dp_set(u, 'true', s0, a1, a2, a3, a4)
      call set_nan(s0, .false.); call set_nan(a1, .false.); call set_nan(a2, .false.); call set_nan(a3, .false.); call set_nan(a4, .false.)
      call emit_dp_set(u, 'false', s0, a1, a2, a3, a4)

      s0 = 0.0_dp; a1 = 0.0_dp; a2 = 0.0_dp; a3 = 0.0_dp; a4 = 0.0_dp
      call set_to_NaN(s0)
      call fill_with_NaNs(a1)
      call fill_with_NaNs_2D(a2)
      call fill_with_NaNs_3D(a3)
      call fill_with_NaNs_4D(a4)
      call emit_dp_set(u, 'fill', s0, a1, a2, a3, a4)
   end subroutine emit_nan_dp_suite

   subroutine emit_dp_set(u, smode, s0, a1, a2, a3, a4)
      integer, intent(in) :: u
      character(len=*), intent(in) :: smode
      real(dp), intent(in) :: s0, a1(3), a2(2,3), a3(2,2,2), a4(2,2,2,2)
      integer :: i, j, k, l, idx
      write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16)') 'nan_dp_set', char(9), 'dp_0d_'//trim(smode), char(9), 0, char(9), trim(smode), char(9), 1, char(9), transfer(s0, 0_int64)
      do i = 1, 3
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16)') 'nan_dp_set', char(9), 'dp_1d_'//trim(smode), char(9), 1, char(9), trim(smode), char(9), i, char(9), transfer(a1(i), 0_int64)
      end do
      idx = 0
      do i = 1, 2
         do j = 1, 3
            idx = idx + 1
            write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16)') 'nan_dp_set', char(9), 'dp_2d_'//trim(smode), char(9), 2, char(9), trim(smode), char(9), idx, char(9), transfer(a2(i,j), 0_int64)
         end do
      end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2
         idx = idx + 1
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16)') 'nan_dp_set', char(9), 'dp_3d_'//trim(smode), char(9), 3, char(9), trim(smode), char(9), idx, char(9), transfer(a3(i,j,k), 0_int64)
      end do; end do; end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2; do l = 1, 2
         idx = idx + 1
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16)') 'nan_dp_set', char(9), 'dp_4d_'//trim(smode), char(9), 4, char(9), trim(smode), char(9), idx, char(9), transfer(a4(i,j,k,l), 0_int64)
      end do; end do; end do; end do
   end subroutine emit_dp_set

   ! -------------------------------------------------------------------------
   ! Section 3c: utils_nan_qp + is_bad_quad
   ! -------------------------------------------------------------------------
   subroutine emit_nan_qp_suite(u)
      integer, intent(in) :: u
      integer(int64) :: qlo(16), qhi(16), pair(2)
      real(qp) :: x, s0, a1(3), a2(2, 3), a3(2, 2, 2), a4(2, 2, 2, 2)
      integer :: i
      logical :: b_bad, b_quad, b_nan, b_sig, b_qui, b_inf

      qlo = [ &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000001', int64), int(Z'0000000000000001', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'FFFFFFFFFFFFFFFF', int64), &
         int(Z'FFFFFFFFFFFFFFFF', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000001', int64), &
         int(Z'0000000000000001', int64), int(Z'0000000000000001', int64), &
         int(Z'0000000000000001', int64), int(Z'0000000000000000', int64)  &
      ]
      qhi = [ &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'0001000000000000', int64), int(Z'8001000000000000', int64), &
         int(Z'3FFF000000000000', int64), int(Z'7FFEFFFFFFFFFFFF', int64), &
         int(Z'FFFEFFFFFFFFFFFF', int64), int(Z'7FFF000000000000', int64), &
         int(Z'FFFF000000000000', int64), int(Z'7FFF000000000000', int64), &
         int(Z'FFFF000000000000', int64), int(Z'7FFF100000000000', int64), &
         int(Z'7FFF800000000000', int64), int(Z'FFFF800000000001', int64)  &
      ]
      do i = 1, 16
         pair = [qlo(i), qhi(i)]
         x = transfer(pair, 0.0_qp)
         b_bad = is_bad(x)
         b_quad = is_bad_quad(x)
         b_nan = is_nan(x)
         b_sig = is_nan(x, .true.)
         b_qui = is_nan(x, .false.)
         b_inf = is_inf(x)
         write(u, '(A,A,A,I0,A,Z16.16,A,Z16.16,6(A,L1))') &
            'nan_qp_pred', char(9), 'qp_', i, char(9), qlo(i), char(9), qhi(i), &
            char(9), b_bad, char(9), b_quad, char(9), b_nan, char(9), b_sig, char(9), b_qui, char(9), b_inf
      end do

      call set_nan(s0); call set_nan(a1); call set_nan(a2); call set_nan(a3); call set_nan(a4)
      call emit_qp_set(u, 'default', s0, a1, a2, a3, a4)
      call set_nan(s0, .true.); call set_nan(a1, .true.); call set_nan(a2, .true.); call set_nan(a3, .true.); call set_nan(a4, .true.)
      call emit_qp_set(u, 'true', s0, a1, a2, a3, a4)
      call set_nan(s0, .false.); call set_nan(a1, .false.); call set_nan(a2, .false.); call set_nan(a3, .false.); call set_nan(a4, .false.)
      call emit_qp_set(u, 'false', s0, a1, a2, a3, a4)
   end subroutine emit_nan_qp_suite

   subroutine emit_qp_set(u, smode, s0, a1, a2, a3, a4)
      integer, intent(in) :: u
      character(len=*), intent(in) :: smode
      real(qp), intent(in) :: s0, a1(3), a2(2,3), a3(2,2,2), a4(2,2,2,2)
      integer(int64) :: p(2)
      integer :: i, j, k, l, idx
      p = transfer(s0, p)
      write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16,A,Z16.16)') 'nan_qp_set', char(9), 'qp_0d_'//trim(smode), char(9), 0, char(9), trim(smode), char(9), 1, char(9), p(1), char(9), p(2)
      do i = 1, 3
         p = transfer(a1(i), p)
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16,A,Z16.16)') 'nan_qp_set', char(9), 'qp_1d_'//trim(smode), char(9), 1, char(9), trim(smode), char(9), i, char(9), p(1), char(9), p(2)
      end do
      idx = 0
      do i = 1, 2
         do j = 1, 3
            idx = idx + 1
            p = transfer(a2(i,j), p)
            write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16,A,Z16.16)') 'nan_qp_set', char(9), 'qp_2d_'//trim(smode), char(9), 2, char(9), trim(smode), char(9), idx, char(9), p(1), char(9), p(2)
         end do
      end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2
         idx = idx + 1
         p = transfer(a3(i,j,k), p)
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16,A,Z16.16)') 'nan_qp_set', char(9), 'qp_3d_'//trim(smode), char(9), 3, char(9), trim(smode), char(9), idx, char(9), p(1), char(9), p(2)
      end do; end do; end do
      idx = 0
      do i = 1, 2; do j = 1, 2; do k = 1, 2; do l = 1, 2
         idx = idx + 1
         p = transfer(a4(i,j,k,l), p)
         write(u, '(A,A,A,A,I0,A,A,A,I0,A,Z16.16,A,Z16.16)') 'nan_qp_set', char(9), 'qp_4d_'//trim(smode), char(9), 4, char(9), trim(smode), char(9), idx, char(9), p(1), char(9), p(2)
      end do; end do; end do; end do
   end subroutine emit_qp_set

   ! -------------------------------------------------------------------------
   ! Section 4: token stream grid
   ! -------------------------------------------------------------------------
   subroutine emit_token_suite(u)
      integer, intent(in) :: u
      character(len=1024) :: sample, long_line
      logical :: ok
      ok = c_mkdir_p('build/fs_sandbox') == 0
      if (.not. ok) stop 'failed to create fs_sandbox for tokens'

      ! Case 1: empty stream
      call run_token_case(u, 'empty', '', 256, 256)

      ! Case 2: upstream token.txt style + inline !, &, tabs, quotes
      sample = char(10) // &
         '      ! test token reader' // char(10) // &
         '      ' // char(10) // &
         '      file = "token.txt"' // char(10) // &
         '      file2 = ''token2.txt''' // char(10) // &
         '      add_isos(ih1, ihe4, ic12)' // char(10) // &
         '      add_reactions(' // char(10) // &
         '          rc12pg,           ! c12(p,g)n13' // char(10) // &
         '          rc12ap            ! c12(a,p)n15' // char(10) // &
         '          )' // char(10) // &
         'add_isos(ih1, ihe4, & ! ignore &' // char(10) // &
         ' ic12!inline' // char(10) // ')'
      call run_token_case(u, 'mesa_net', trim(sample), 256, 256)

      ! Case 3: edge chars inside names, empty quotes, trailing spaces in quotes, unterminated quote, trailing tab
      sample = 'a!b c&d e''f' // char(9) // 'g & !x' // char(10) // &
               '"" '''' ''abc   '' "unterm' // char(10) // &
               'tailtab' // char(9) // '  ' // char(10) // &
               'ab' // char(13) // char(10) // 'cd ' // char(13) // char(10) // 'xy' // char(13) // 'zz' // char(10)
      call run_token_case(u, 'edges_crlf', trim(sample), 256, 256)

      ! Case 4: short string buffer truncation (string_len = 3)
      call run_token_case(u, 'trunc_str3', 'abcdef ''xyz12'' "pqrst" q', 256, 3)

      ! Case 5: short line buffer truncation (buffer_len = 5)
      call run_token_case(u, 'trunc_buf5', 'abc def' // char(10) // '123456789', 5, 256)

      ! Case 6: >256 char line & name with default 256 buffer
      long_line = repeat('z', 270) // ' end'
      call run_token_case(u, 'long_270', trim(long_line), 256, 256)
   end subroutine emit_token_suite

   subroutine run_token_case(u, cid, stream, buf_len, str_len)
      integer, intent(in) :: u, buf_len, str_len
      character(len=*), intent(in) :: cid, stream
      character(len=2048) :: shex, thex
      character(len=buf_len) :: buffer
      character(len=str_len) :: str_buf
      integer :: fu, iounit, ierr, n, i, t, seq, ln
      character(len=64) :: fpath

      fpath = 'build/fs_sandbox/tok_' // trim(cid) // '.txt'
      open(newunit=fu, file=trim(fpath), access='stream', form='unformatted', status='replace', action='write')
      if (len(stream) > 0) write(fu) stream
      close(fu)

      call bytes_to_hex(stream, shex)
      write(u, '(A,A,A,A,I0,A,I0,A,A)') &
         'token_case', char(9), trim(cid), char(9), buf_len, char(9), str_len, char(9), trim(shex)

      iounit = alloc_iounit(ierr)
      if (ierr /= 0) stop 'alloc_iounit failed'
      open(unit=iounit, file=trim(fpath), action='read', status='old', iostat=ierr)
      if (ierr /= 0) stop 'open token file failed'
      n = 0; i = 0; seq = 0
      buffer = ''; str_buf = ''
      do
         t = token(iounit, n, i, buffer, str_buf)
         seq = seq + 1
         if (t == string_token .or. t == name_token) then
            ln = len_trim(str_buf)
            call bytes_to_hex(str_buf(1:ln), thex)
         else
            thex = '-'
         end if
         write(u, '(A,A,A,A,I0,A,I0,A,A)') &
            'token_item', char(9), trim(cid), char(9), seq, char(9), t, char(9), trim(thex)
         if (t == eof_token) exit
      end do
      close(iounit)
      call free_iounit(iounit)
   end subroutine run_token_case

   ! -------------------------------------------------------------------------
   ! Section 5: split_line, strip, StrUpCase, StrLowCase, switch_str, remove_underbars
   ! -------------------------------------------------------------------------
   subroutine emit_string_suite(u)
      integer, intent(in) :: u

      ! split_line cases (valid bounds: k <= len(line))
      call emit_split_one(u, 'empty_0', '', 0)
      call emit_split_one(u, 'nom_3', 'alpha   beta  gamma delta ', 3)
      call emit_split_one(u, 'nom_4', 'alpha   beta  gamma delta ', 4)
      call emit_split_one(u, 'lead_sp', ' a b', 2)
      call emit_split_one(u, 'drop_last', 'a bc', 2)
      call emit_split_one(u, 'tab_in', 'a'//char(9)//'b c ', 2)
      call emit_split_one(u, 'multi_sp', '   a   b   ', 3)
      call emit_split_one(u, 'single', 'single ', 1)
      call emit_split_one(u, 'lead_only', '  x', 1)

      ! strip cases
      call emit_strip_one(u, 'quotes', '"12.3.4"', '"')
      call emit_strip_one(u, 'dashes', 'a-b-c', '-')
      call emit_strip_one(u, 'set_multi', 'hello world', 'lo')
      call emit_strip_one(u, 'empty_set', 'abcd', '')
      call emit_strip_one(u, 'empty_str', '', 'abc')
      call emit_strip_one(u, 'all_match', 'aaaa', 'a')
      call emit_strip_one(u, 'trail_sp', 'a-b  ', '-')
      call emit_strip_one(u, 'trail_all', 'a ', 'a')
      call emit_strip_one(u, 'tab_sp', '  a'//char(9)//'b  ', 'ab')

      ! StrUpCase & StrLowCase
      call emit_case_one(u, 'empty', '')
      call emit_case_one(u, 'spaces', '   ')
      call emit_case_one(u, 'mixed', 'aBc_12!zZ')
      call emit_case_one(u, 'alpha_lo', 'abcdefghijklmnopqrstuvwxyz')
      call emit_case_one(u, 'alpha_hi', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
      call emit_case_one(u, 'tab_trail', 'h1_He4'//char(9)//' ')

      ! switch_str
      call emit_switch_one(u, 'true_trim', 'yes   ', 'no  ', .true.)
      call emit_switch_one(u, 'false_trim', 'yes   ', 'no  ', .false.)
      call emit_switch_one(u, 'empty_both', '', 'fallback', .true.)
      call emit_switch_one(u, 'exact_256', repeat('x', 256), 'no', .true.)
      call emit_switch_one(u, 'trunc_270', repeat('y', 270), 'no', .true.)
      call emit_switch_one(u, 'sp_254_256', repeat('a', 254)//'  '//'bcd', 'no', .true.)

      ! remove_underbars
      call emit_ru_one(u, 'nom', 'star_mass_msun   ')
      call emit_ru_one(u, 'only_u', '___')
      call emit_ru_one(u, 'tab_nl', 'a_b'//char(9)//char(10)//'  ')
   end subroutine emit_string_suite

   subroutine emit_split_one(u, cid, raw, num)
      integer, intent(in) :: u, num
      character(len=*), intent(in) :: cid, raw
      character(len=64) :: out_arr(8)
      character(len=256) :: in_hex, p_hex
      character(len=2048) :: joined
      integer :: i, ln

      call bytes_to_hex(raw, in_hex)
      out_arr = ''
      call split_line(raw, num, out_arr(1:max(1, num)))
      if (num == 0) then
         joined = '-'
      else
         joined = ''
         do i = 1, num
            ln = len_trim(out_arr(i))
            call bytes_to_hex(out_arr(i)(1:ln), p_hex)
            if (i == 1) then
               joined = trim(p_hex)
            else
               joined = trim(joined) // '|' // trim(p_hex)
            end if
         end do
      end if
      write(u, '(A,A,A,A,I0,A,A,A,A)') &
         'split_line', char(9), trim(cid), char(9), num, char(9), trim(in_hex), char(9), trim(joined)
   end subroutine emit_split_one

   subroutine emit_strip_one(u, cid, raw, set)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, raw, set
      character(len=256) :: buf, in_hex, set_hex, out_hex
      integer :: ln
      call bytes_to_hex(raw, in_hex)
      call bytes_to_hex(set, set_hex)
      buf = raw
      call strip(buf, set)
      ln = len_trim(buf)
      call bytes_to_hex(buf(1:ln), out_hex)
      write(u, '(A,A,A,A,A,A,A,A,A)') &
         'strip', char(9), trim(cid), char(9), trim(in_hex), char(9), trim(set_hex), char(9), trim(out_hex)
   end subroutine emit_strip_one

   subroutine emit_case_one(u, cid, raw)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, raw
      character(len=256) :: in_hex, up_hex, low_hex
      call bytes_to_hex(raw, in_hex)
      call bytes_to_hex(StrUpCase(raw), up_hex)
      call bytes_to_hex(StrLowCase(raw), low_hex)
      write(u, '(A,A,A,A,A,A,A,A,A)') &
         'str_case', char(9), trim(cid), char(9), trim(in_hex), char(9), trim(up_hex), char(9), trim(low_hex)
   end subroutine emit_case_one

   subroutine emit_switch_one(u, cid, s1, s2, flag)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, s1, s2
      logical, intent(in) :: flag
      character(len=1024) :: s1_hex, s2_hex, out_hex
      character(len=strlen) :: res
      integer :: ln
      call bytes_to_hex(s1, s1_hex)
      call bytes_to_hex(s2, s2_hex)
      res = switch_str(s1, s2, flag)
      ln = len_trim(res)
      call bytes_to_hex(res(1:ln), out_hex)
      write(u, '(A,A,A,A,L1,A,A,A,A,A,A)') &
         'switch_str', char(9), trim(cid), char(9), flag, char(9), trim(s1_hex), char(9), trim(s2_hex), char(9), trim(out_hex)
   end subroutine emit_switch_one

   subroutine emit_ru_one(u, cid, raw)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, raw
      character(len=256) :: in_hex, out_hex, out_str
      integer :: ln
      call bytes_to_hex(raw, in_hex)
      call remove_underbars(raw, out_str)
      ln = len_trim(raw)
      call bytes_to_hex(out_str(1:ln), out_hex)
      write(u, '(A,A,A,A,A,A,A)') &
         'remove_underbars', char(9), trim(cid), char(9), trim(in_hex), char(9), trim(out_hex)
   end subroutine emit_ru_one

   ! -------------------------------------------------------------------------
   ! Section 6: utils_system + utils_lib filesystem routines
   ! -------------------------------------------------------------------------
   subroutine emit_sys_suite(u)
      integer, intent(in) :: u
      integer :: fu, st, res
      logical :: ex
      character(len=64) :: buf
      character(len=256) :: phex
      character(len=4100) :: huge_path

      ! Create seed file build/fs_sandbox/src.txt and reg_file
      open(newunit=fu, file='build/fs_sandbox/src.txt', access='stream', form='unformatted', status='replace', action='write')
      write(fu) 'hello mesa 26.4.1' // char(10)
      close(fu)

      open(newunit=fu, file='build/fs_sandbox/reg_file', status='replace', action='write')
      write(fu, '(A)') 'file'
      close(fu)

      ex = c_is_dir('')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'is_dir_empty', char(9), 'is_dir', char(9), 0, char(9), ex, char(9), '-'
      ex = c_is_dir('   ')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'is_dir_spaces', char(9), 'is_dir', char(9), 0, char(9), ex, char(9), '-'
      ex = c_is_dir('build/fs_sandbox/src.txt')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'is_dir_file', char(9), 'is_dir', char(9), 0, char(9), ex, char(9), '-'
      ex = folder_exists('build/fs_sandbox/missing_dir   ')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'folder_missing', char(9), 'folder_exists', char(9), 0, char(9), ex, char(9), '-'

      res = c_mkdir_p('build/fs_sandbox/a/b   ')
      ex = c_is_dir('build/fs_sandbox/a/b')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mkdir_p_nested', char(9), 'mkdir_p', char(9), res, char(9), ex, char(9), '-'
      res = c_mkdir_p('build/fs_sandbox/a/b')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mkdir_p_exists', char(9), 'mkdir_p', char(9), res, char(9), c_is_dir('build/fs_sandbox/a/b'), char(9), '-'
      res = c_mkdir_p('build/fs_sandbox/reg_file')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mkdir_p_regfile', char(9), 'mkdir_p', char(9), res, char(9), c_is_dir('build/fs_sandbox/reg_file'), char(9), '-'
      res = c_mkdir_p('build/fs_sandbox/reg_file/sub')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mkdir_p_under_file', char(9), 'mkdir_p', char(9), res, char(9), .false., char(9), '-'
      huge_path = repeat('x', 4096)
      res = c_mkdir_p(huge_path)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mkdir_p_4096', char(9), 'mkdir_p', char(9), res, char(9), .false., char(9), '-'

      call mkdir('build/fs_sandbox/c/d  ')
      ex = folder_exists('build/fs_sandbox/c/d')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'lib_mkdir', char(9), 'mkdir', char(9), 0, char(9), ex, char(9), '-'

      res = c_cp('build/fs_sandbox/src.txt   ', 'build/fs_sandbox/c1.txt  ')
      buf = ''
      open(newunit=fu, file='build/fs_sandbox/c1.txt', access='stream', form='unformatted', status='old', action='read', iostat=st)
      read(fu, iostat=st) buf(1:18)
      close(fu)
      call bytes_to_hex(buf(1:18), phex)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_ok', char(9), 'cp', char(9), res, char(9), .true., char(9), trim(phex)

      res = c_cp('build/fs_sandbox/missing.txt', 'build/fs_sandbox/c_miss.txt')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_missing_src', char(9), 'cp', char(9), res, char(9), .false., char(9), '-'
      res = c_cp('build/fs_sandbox/src.txt', 'build/fs_sandbox/no_dir/c_bad.txt')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_bad_dest', char(9), 'cp', char(9), res, char(9), .false., char(9), '-'
      res = c_cp('build/fs_sandbox/a', 'build/fs_sandbox/c_dir.txt')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_dir_src', char(9), 'cp', char(9), res, char(9), .false., char(9), '-'

      call cp_file('build/fs_sandbox/src.txt', 'build/fs_sandbox/c2.txt')
      buf = ''
      open(newunit=fu, file='build/fs_sandbox/c2.txt', access='stream', form='unformatted', status='old', action='read', iostat=st)
      read(fu, iostat=st) buf(1:18)
      close(fu)
      call bytes_to_hex(buf(1:18), phex)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_file_ok', char(9), 'cp_file', char(9), 0, char(9), .true., char(9), trim(phex)
      call cp_file('build/fs_sandbox/missing.txt', 'build/fs_sandbox/c_skip.txt', skip_errors=.true.)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'cp_file_skip', char(9), 'cp_file', char(9), 0, char(9), .true., char(9), '-'

      res = c_mv('build/fs_sandbox/c1.txt   ', 'build/fs_sandbox/m1.txt  ')
      inquire(file='build/fs_sandbox/c1.txt', exist=ex)
      buf = ''
      open(newunit=fu, file='build/fs_sandbox/m1.txt', access='stream', form='unformatted', status='old', action='read', iostat=st)
      read(fu, iostat=st) buf(1:18)
      close(fu)
      call bytes_to_hex(buf(1:18), phex)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mv_ok', char(9), 'mv', char(9), res, char(9), .not. ex, char(9), trim(phex)

      res = c_mv('build/fs_sandbox/missing.txt', 'build/fs_sandbox/m_miss.txt')
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mv_missing_src', char(9), 'mv', char(9), res, char(9), .false., char(9), '-'

      call mv('build/fs_sandbox/c2.txt', 'build/fs_sandbox/m2.txt', skip_errors=.false.)
      inquire(file='build/fs_sandbox/m2.txt', exist=ex)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mv_lib_ok', char(9), 'lib_mv', char(9), 0, char(9), ex, char(9), '-'
      call mv('build/fs_sandbox/missing.txt', 'build/fs_sandbox/m_skip.txt', skip_errors=.true.)
      write(u, '(A,A,A,A,A,A,I0,A,L1,A,A)') 'sys_fs', char(9), 'mv_lib_skip', char(9), 'lib_mv', char(9), 0, char(9), .true., char(9), '-'
   end subroutine emit_sys_suite

   ! -------------------------------------------------------------------------
   ! Section 7: utils_OMP_GET_MAX_THREADS / utils_OMP_SET_NUM_THREADS & get_mesasdk_version & error rows
   ! -------------------------------------------------------------------------
   subroutine emit_omp_suite(u)
      integer, intent(in) :: u
      integer :: n
      n = utils_OMP_GET_MAX_THREADS()
      write(u, '(A,A,A,A,A,A,I0,A,I0)') 'omp_threads', char(9), 'init_env1', char(9), 'get', char(9), 0, char(9), n
      call utils_OMP_SET_NUM_THREADS(4)
      n = utils_OMP_GET_MAX_THREADS()
      write(u, '(A,A,A,A,A,A,I0,A,I0)') 'omp_threads', char(9), 'set_4', char(9), 'set', char(9), 4, char(9), n
      call utils_OMP_SET_NUM_THREADS(0)
      n = utils_OMP_GET_MAX_THREADS()
      write(u, '(A,A,A,A,A,A,I0,A,I0)') 'omp_threads', char(9), 'set_0', char(9), 'set', char(9), 0, char(9), n
      call utils_OMP_SET_NUM_THREADS(-1)
      n = utils_OMP_GET_MAX_THREADS()
      write(u, '(A,A,A,A,A,A,I0,A,I0)') 'omp_threads', char(9), 'reset_neg1', char(9), 'set', char(9), -1, char(9), n
   end subroutine emit_omp_suite

   subroutine emit_sdk_one(u, cid)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid
      character(len=256) :: ver, vhex
      integer :: ierr, ln
      call get_mesasdk_version(ver, ierr)
      ln = len_trim(ver)
      call bytes_to_hex(ver(1:ln), vhex)
      write(u, '(A,A,A,A,I0,A,A)') 'sdk_ver', char(9), trim(cid), char(9), ierr, char(9), trim(vhex)
   end subroutine emit_sdk_one

   subroutine append_error_row(u, cid, rc_str, log_path)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, rc_str, log_path
      integer :: fu, st, ln
      character(len=512) :: line1, line2, combined, mhex
      open(newunit=fu, file=trim(log_path), status='old', action='read', iostat=st)
      if (st /= 0) stop 'failed to read err log'
      line1 = ''; line2 = ''
      read(fu, '(A)', iostat=st) line1
      read(fu, '(A)', iostat=st) line2
      close(fu)
      combined = trim(adjustl(line1)) // '|' // trim(adjustl(line2))
      ln = len_trim(combined)
      call bytes_to_hex(combined(1:ln), mhex)
      write(u, '(A,A,A,A,A,A,A)') 'sys_err', char(9), trim(cid), char(9), trim(rc_str), char(9), trim(mhex)
   end subroutine append_error_row

end program gen_utils_r2_oracles
