! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 reference oracles from compiled `libutils.a` for
! `integer_dict` (`#1109` descending order, hash lookup, 50-byte keys),
! `integer_idict` (`#1109` descending order, `i32` keys/values),
! `remove_underbars` (`#1119` trailing ASCII space `len_trim`), and
! IEEE-754 `utils_nan_dp` bit patterns.

module utils_oracle_callbacks
   use utils_def, only: maxlen_key_string
   implicit none
   integer :: map_unit = -1
   character(len=32) :: map_case = ''
   integer :: map_seq = 0
contains
   subroutine emit_dict_map_row(key, value, ierr)
      character(len=*), intent(in) :: key
      integer, intent(in) :: value
      integer, intent(out) :: ierr
      character(len=256) :: khex
      integer :: n
      ierr = 0
      map_seq = map_seq + 1
      n = len_trim(key)
      call bytes_to_hex(key(1:n), khex)
      write(map_unit, '(A,A,A,A,I0,A,I0,A,A)') &
         'dict_map', char(9), trim(map_case), char(9), map_seq, char(9), value, char(9), trim(khex)
   end subroutine emit_dict_map_row

   subroutine emit_idict_map_row(key1, key2, value, ierr)
      integer, intent(in) :: key1, key2, value
      integer, intent(out) :: ierr
      ierr = 0
      map_seq = map_seq + 1
      write(map_unit, '(A,A,A,A,I0,A,I0,A,I0,A,I0)') &
         'idict_map', char(9), trim(map_case), char(9), map_seq, char(9), key1, char(9), key2, char(9), value
   end subroutine emit_idict_map_row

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
end module utils_oracle_callbacks

program gen_utils_dict_oracles
   use, intrinsic :: iso_fortran_env, only: int32, int64, compiler_version
   use const_def, only: dp
   use utils_def
   use utils_lib
   use utils_nan, only: is_nan, is_inf
   use utils_oracle_callbacks
   implicit none

   character(len=512) :: out_path, mesa_dir, sdk_ver, mesa_ver
   integer :: unit_out, ios

   call get_command_argument(1, out_path)
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_utils_dict_oracles.tsv'

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call read_mesa_version(mesa_dir, mesa_ver)

   open(newunit=unit_out, file=trim(out_path), status='replace', action='write', iostat=ios)
   if (ios /= 0) stop 'Failed to open utils oracle TSV'

   write(unit_out, '(A)') '# MESA 26.4.1 Utils Dictionary, String, and NaN Oracles (#1109, #1119, #1377)'
   write(unit_out, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(unit_out, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(unit_out, '(A)') '# math_backend: CRMATH'
   write(unit_out, '(A)') '# compiler: ' // trim(compiler_version())
   write(unit_out, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(unit_out, '(A)') '# Row schemas:'
   write(unit_out, '(A)') '#   dict_empty_hash <case> <ierr>'
   write(unit_out, '(A)') '#   dict_def <case> <step> <dup> <ierr> <val> <key_hex>'
   write(unit_out, '(A)') '#   dict_lookup <case> <hashed> <ierr> <val> <key_hex>'
   write(unit_out, '(A)') '#   dict_size <case> <sz>'
   write(unit_out, '(A)') '#   dict_entry <case> <seq> <val> <key_hex>'
   write(unit_out, '(A)') '#   dict_map <case> <seq> <val> <key_hex>'
   write(unit_out, '(A)') '#   idict_empty_hash <case> <ierr>'
   write(unit_out, '(A)') '#   idict_def <case> <step> <dup> <ierr> <k1> <k2> <val>'
   write(unit_out, '(A)') '#   idict_lookup <case> <hashed> <ierr> <k1> <k2> <val>'
   write(unit_out, '(A)') '#   idict_size <case> <sz>'
   write(unit_out, '(A)') '#   idict_entry <case> <seq> <k1> <k2> <val>'
   write(unit_out, '(A)') '#   idict_map <case> <seq> <k1> <k2> <val>'
   write(unit_out, '(A)') '#   remove_underbars <case> <in_hex> <out_hex>'
   write(unit_out, '(A)') '#   nan_const <set_to_nan_hex> <quiet_nan_hex> <signaling_nan_hex>'
   write(unit_out, '(A)') '#   nan_dp <case> <x_hex> <is_bad> <is_nan> <is_nan_sig> <is_nan_qui> <is_inf>'

   call emit_dict_suite(unit_out)
   call emit_idict_suite(unit_out)
   call emit_remove_underbars_suite(unit_out)
   call emit_nan_dp_suite(unit_out)

   close(unit_out)

contains

   subroutine emit_dict_def_row(u, cid, step, key, val, dup, ierr)
      integer, intent(in) :: u, step, val, ierr
      character(len=*), intent(in) :: cid, key
      logical, intent(in) :: dup
      character(len=256) :: khex
      call bytes_to_hex(key, khex)
      write(u, '(A,A,A,A,I0,A,L1,A,I0,A,I0,A,A)') &
         'dict_def', char(9), trim(cid), char(9), step, char(9), dup, char(9), ierr, char(9), val, char(9), trim(khex)
   end subroutine emit_dict_def_row

   subroutine emit_dict_lookup_row(u, cid, hashed, key, val, ierr)
      integer, intent(in) :: u, val, ierr
      character(len=*), intent(in) :: cid, key
      logical, intent(in) :: hashed
      character(len=256) :: khex
      call bytes_to_hex(key, khex)
      write(u, '(A,A,A,A,L1,A,I0,A,I0,A,A)') &
         'dict_lookup', char(9), trim(cid), char(9), hashed, char(9), ierr, char(9), val, char(9), trim(khex)
   end subroutine emit_dict_lookup_row

   subroutine emit_dict_entries_and_map(u, cid, dict)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid
      type(integer_dict), pointer :: dict
      character(len=maxlen_key_string), pointer :: keys(:)
      integer, pointer :: vals(:)
      character(len=256) :: khex
      integer :: i, sz, n
      sz = integer_dict_size(dict)
      write(u, '(A,A,A,A,I0)') 'dict_size', char(9), trim(cid), char(9), sz
      allocate(keys(sz), vals(sz))
      call get_dict_entries(dict, keys, vals)
      do i = 1, sz
         n = len_trim(keys(i))
         call bytes_to_hex(keys(i)(1:n), khex)
         write(u, '(A,A,A,A,I0,A,I0,A,A)') &
            'dict_entry', char(9), trim(cid), char(9), i, char(9), vals(i), char(9), trim(khex)
      end do
      deallocate(keys, vals)
      map_unit = u
      map_case = cid
      map_seq = 0
      call integer_dict_map(dict, emit_dict_map_row)
   end subroutine emit_dict_entries_and_map

   subroutine emit_dict_suite(u)
      integer, intent(in) :: u
      type(integer_dict), pointer :: dict
      character(len=4) :: keys_iso(19)
      character(len=60) :: k60
      character(len=55) :: k55
      character(len=50) :: k50
      character(len=20) :: probe
      integer :: i, val, ierr, step
      logical :: dup

      keys_iso = [ &
         'he4 ', 'c12 ', 'n14 ', 'o16 ', 'ne20', 'mg24', 'si28', 's32 ', 'ar36', 'ca40', &
         'ti44', 'cr48', 'fe52', 'fe54', 'fe56', 'ni56', 'neut', 'h1  ', 'prot' &
      ]

      nullify(dict)
      call integer_dict_create_hash(dict, ierr)
      write(u, '(A,A,A,A,I0)') 'dict_empty_hash', char(9), 'empty', char(9), ierr

      step = 0
      do i = 1, 19
         step = step + 1
         call integer_dict_define_and_report_duplicates(dict, trim(keys_iso(i)), i, dup, ierr)
         call emit_dict_def_row(u, 'iso', step, trim(keys_iso(i)), i, dup, ierr)
      end do
      step = step + 1
      call integer_dict_define_and_report_duplicates(dict, 'o16', 6, dup, ierr)
      call emit_dict_def_row(u, 'iso', step, 'o16', 6, dup, ierr)
      step = step + 1
      call integer_dict_define_and_report_duplicates(dict, 'ne20', 7, dup, ierr)
      call emit_dict_def_row(u, 'iso', step, 'ne20', 7, dup, ierr)

      ! Note upstream do_integer_dict_lookup builds hash internally; test both
      ! explicit create_hash and redefine-after-hash
      call integer_dict_create_hash(dict, ierr)
      if (ierr /= 0) stop 'dict_create_hash failed'

      step = step + 1
      call integer_dict_define_and_report_duplicates(dict, 'o16', 4, dup, ierr)
      call emit_dict_def_row(u, 'iso', step, 'o16', 4, dup, ierr)
      step = step + 1
      call integer_dict_define_and_report_duplicates(dict, 'ne20', 5, dup, ierr)
      call emit_dict_def_row(u, 'iso', step, 'ne20', 5, dup, ierr)

      call emit_dict_entries_and_map(u, 'iso', dict)

      do i = 1, 19
         call integer_dict_lookup(dict, trim(keys_iso(i)), val, ierr)
         call emit_dict_lookup_row(u, 'iso', .false., trim(keys_iso(i)), val, ierr)
      end do
      call integer_dict_lookup(dict, 'missing', val, ierr)
      call emit_dict_lookup_row(u, 'iso', .false., 'missing', val, ierr)

      call integer_dict_create_hash(dict, ierr)
      if (ierr /= 0) stop 'dict_create_hash 2 failed'
      do i = 1, 19
         call integer_dict_lookup(dict, trim(keys_iso(i)), val, ierr)
         call emit_dict_lookup_row(u, 'iso', .true., trim(keys_iso(i)), val, ierr)
      end do
      call integer_dict_lookup(dict, 'missing', val, ierr)
      call emit_dict_lookup_row(u, 'iso', .true., 'missing', val, ierr)
      call integer_dict_free(dict)

      ! Case 2: 50-byte key truncation, trailing spaces vs tabs, empty key, mixed case
      nullify(dict)
      k60 = repeat('k', 60)
      k55 = repeat('k', 55)
      k50 = repeat('k', 50)
      call integer_dict_define_and_report_duplicates(dict, k60, 7, dup, ierr)
      call emit_dict_def_row(u, 'edge', 1, k60, 7, dup, ierr)
      call integer_dict_define_and_report_duplicates(dict, k55, 8, dup, ierr)
      call emit_dict_def_row(u, 'edge', 2, k55, 8, dup, ierr)
      call integer_dict_define_and_report_duplicates(dict, 'he4', 1, dup, ierr)
      call emit_dict_def_row(u, 'edge', 3, 'he4', 1, dup, ierr)
      probe = 'he4'//achar(9)
      call integer_dict_define_and_report_duplicates(dict, trim(probe), 2, dup, ierr)
      call emit_dict_def_row(u, 'edge', 4, trim(probe), 2, dup, ierr)
      call integer_dict_define_and_report_duplicates(dict, '', 9, dup, ierr)
      call emit_dict_def_row(u, 'edge', 5, '', 9, dup, ierr)
      call integer_dict_define_and_report_duplicates(dict, 'Zebra', 10, dup, ierr)
      call emit_dict_def_row(u, 'edge', 6, 'Zebra', 10, dup, ierr)
      call integer_dict_define_and_report_duplicates(dict, 'alpha', 11, dup, ierr)
      call emit_dict_def_row(u, 'edge', 7, 'alpha', 11, dup, ierr)

      call emit_dict_entries_and_map(u, 'edge', dict)

      call integer_dict_create_hash(dict, ierr)
      if (ierr /= 0) stop 'dict_create_hash edge failed'
      call integer_dict_lookup(dict, k60, val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., k60, val, ierr)
      call integer_dict_lookup(dict, k50, val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., k50, val, ierr)
      call integer_dict_lookup(dict, 'he4   ', val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., 'he4   ', val, ierr)
      call integer_dict_lookup(dict, trim(probe), val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., trim(probe), val, ierr)
      call integer_dict_lookup(dict, '   ', val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., '   ', val, ierr)
      call integer_dict_lookup(dict, 'Zebra', val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., 'Zebra', val, ierr)
      call integer_dict_lookup(dict, 'alpha', val, ierr)
      call emit_dict_lookup_row(u, 'edge', .true., 'alpha', val, ierr)
      call integer_dict_free(dict)
   end subroutine emit_dict_suite

   subroutine emit_idict_def_row(u, cid, step, k1, k2, val, dup, ierr)
      integer, intent(in) :: u, step, k1, k2, val, ierr
      character(len=*), intent(in) :: cid
      logical, intent(in) :: dup
      write(u, '(A,A,A,A,I0,A,L1,A,I0,A,I0,A,I0,A,I0)') &
         'idict_def', char(9), trim(cid), char(9), step, char(9), dup, char(9), &
         ierr, char(9), k1, char(9), k2, char(9), val
   end subroutine emit_idict_def_row

   subroutine emit_idict_lookup_row(u, cid, hashed, k1, k2, val, ierr)
      integer, intent(in) :: u, k1, k2, val, ierr
      character(len=*), intent(in) :: cid
      logical, intent(in) :: hashed
      write(u, '(A,A,A,A,L1,A,I0,A,I0,A,I0,A,I0)') &
         'idict_lookup', char(9), trim(cid), char(9), hashed, char(9), ierr, &
         char(9), k1, char(9), k2, char(9), val
   end subroutine emit_idict_lookup_row

   subroutine emit_idict_entries_and_map(u, cid, idict)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid
      type(integer_idict), pointer :: idict
      integer, pointer, dimension(:) :: k1s, k2s, vals
      integer :: i, sz
      sz = integer_idict_size(idict)
      write(u, '(A,A,A,A,I0)') 'idict_size', char(9), trim(cid), char(9), sz
      allocate(k1s(sz), k2s(sz), vals(sz))
      call get_idict_entries(idict, k1s, k2s, vals)
      do i = 1, sz
         write(u, '(A,A,A,A,I0,A,I0,A,I0,A,I0)') &
            'idict_entry', char(9), trim(cid), char(9), i, char(9), &
            k1s(i), char(9), k2s(i), char(9), vals(i)
      end do
      deallocate(k1s, k2s, vals)
      map_unit = u
      map_case = cid
      map_seq = 0
      call integer_idict_map(idict, emit_idict_map_row)
   end subroutine emit_idict_entries_and_map

   subroutine emit_idict_suite(u)
      integer, intent(in) :: u
      type(integer_idict), pointer :: idict
      integer :: k1s(19), k2s(19), edge_k1(7), edge_k2(7), edge_v(7)
      integer :: i, val, ierr, step
      logical :: dup

      k1s = [4, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 54, 56, 56, 1, 1, 1]
      k2s = [2, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 26, 26, 28, 0, 1, 2]

      nullify(idict)
      call integer_idict_create_hash(idict, ierr)
      write(u, '(A,A,A,A,I0)') 'idict_empty_hash', char(9), 'empty', char(9), ierr

      step = 0
      do i = 1, 19
         step = step + 1
         call integer_idict_define_and_report_duplicates(idict, k1s(i), k2s(i), i, dup, ierr)
         call emit_idict_def_row(u, 'iso', step, k1s(i), k2s(i), i, dup, ierr)
      end do
      step = step + 1
      call integer_idict_define_and_report_duplicates(idict, 16, 8, 6, dup, ierr)
      call emit_idict_def_row(u, 'iso', step, 16, 8, 6, dup, ierr)
      step = step + 1
      call integer_idict_define_and_report_duplicates(idict, 20, 10, 7, dup, ierr)
      call emit_idict_def_row(u, 'iso', step, 20, 10, 7, dup, ierr)

      call integer_idict_create_hash(idict, ierr)
      if (ierr /= 0) stop 'idict_create_hash failed'

      step = step + 1
      call integer_idict_define_and_report_duplicates(idict, 16, 8, 4, dup, ierr)
      call emit_idict_def_row(u, 'iso', step, 16, 8, 4, dup, ierr)
      step = step + 1
      call integer_idict_define_and_report_duplicates(idict, 20, 10, 5, dup, ierr)
      call emit_idict_def_row(u, 'iso', step, 20, 10, 5, dup, ierr)

      call emit_idict_entries_and_map(u, 'iso', idict)

      call integer_idict_create_hash(idict, ierr)
      if (ierr /= 0) stop 'idict_create_hash 2 failed'
      do i = 1, 19
         call integer_idict_lookup(idict, k1s(i), k2s(i), val, ierr)
         call emit_idict_lookup_row(u, 'iso', .true., k1s(i), k2s(i), val, ierr)
      end do
      call integer_idict_lookup(idict, 99, 99, val, ierr)
      call emit_idict_lookup_row(u, 'iso', .true., 99, 99, val, ierr)
      call integer_idict_free(idict)

      ! Case 2: 32-bit signed i32 boundary keys/values and negative ties
      nullify(idict)
      edge_k1 = [196, -51, 0, 0, -2147483647, 2147483647, -51]
      edge_k2 = [48, 885, 0, -1, 2147483647, -2147483647, 885]
      edge_v  = [3, 0, 11, -12, -2147483647, 2147483647, 2]
      do i = 1, 7
         call integer_idict_define_and_report_duplicates(idict, edge_k1(i), edge_k2(i), edge_v(i), dup, ierr)
         call emit_idict_def_row(u, 'i32edge', i, edge_k1(i), edge_k2(i), edge_v(i), dup, ierr)
      end do
      call emit_idict_entries_and_map(u, 'i32edge', idict)
      call integer_idict_create_hash(idict, ierr)
      if (ierr /= 0) stop 'idict_create_hash i32edge failed'
      do i = 1, 7
         call integer_idict_lookup(idict, edge_k1(i), edge_k2(i), val, ierr)
         call emit_idict_lookup_row(u, 'i32edge', .true., edge_k1(i), edge_k2(i), val, ierr)
      end do
      call integer_idict_lookup(idict, 0, 18888888, val, ierr)
      call emit_idict_lookup_row(u, 'i32edge', .true., 0, 18888888, val, ierr)
      call integer_idict_free(idict)
   end subroutine emit_idict_suite

   subroutine emit_one_ru(u, cid, raw)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, raw
      character(len=256) :: in_hex, out_hex, out_str
      integer :: n
      call bytes_to_hex(raw, in_hex)
      call remove_underbars(raw, out_str)
      n = len_trim(raw)
      call bytes_to_hex(out_str(1:n), out_hex)
      write(u, '(A,A,A,A,A,A,A)') &
         'remove_underbars', char(9), trim(cid), char(9), trim(in_hex), char(9), trim(out_hex)
   end subroutine emit_one_ru

   subroutine emit_remove_underbars_suite(u)
      integer, intent(in) :: u
      call emit_one_ru(u, 'trailing_sp', 'star_mass_msun   ')
      call emit_one_ru(u, 'tab_nl_sp', 'a_b'//achar(9)//achar(10)//'  ')
      call emit_one_ru(u, 'leading_sp', '  _x_y_  ')
      call emit_one_ru(u, 'all_spaces', '    ')
      call emit_one_ru(u, 'empty', '')
   end subroutine emit_remove_underbars_suite

   subroutine emit_nan_dp_suite(u)
      integer, intent(in) :: u
      integer(int64) :: vals(6), xb, sb, qb, snb
      real(dp) :: x, s_nan, q_nan, s_def
      integer :: i
      logical :: b_bad, b_nan, b_sig, b_qui, b_inf

      vals(1) = int(Z'0000000000000000', int64) ! +0.0
      vals(2) = int(Z'8000000000000000', int64) ! -0.0
      vals(3) = transfer(-1.0e99_dp, 0_int64)
      vals(4) = int(Z'7FF0000000000000', int64) ! +Inf
      vals(5) = int(Z'FFF0000000000000', int64) ! -Inf
      call set_to_NaN(s_def)
      vals(6) = transfer(s_def, 0_int64)        ! SNAN_64

      call set_nan(s_nan, .true.)
      call set_nan(q_nan, .false.)
      sb = transfer(s_nan, 0_int64)
      qb = transfer(q_nan, 0_int64)
      snb = transfer(s_def, 0_int64)
      write(u, '(A,A,Z16.16,A,Z16.16,A,Z16.16)') &
         'nan_const', char(9), snb, char(9), qb, char(9), sb

      do i = 1, 6
         xb = vals(i)
         x = transfer(xb, 0.0_dp)
         b_bad = is_bad_num(x)
         b_nan = is_nan(x)
         b_sig = is_nan(x, .true.)
         b_qui = is_nan(x, .false.)
         b_inf = is_inf(x)
         write(u, '(A,A,I0,A,Z16.16,5(A,L1))') &
            'nan_dp', char(9) // 'c_', i, char(9), xb, &
            char(9), b_bad, char(9), b_nan, char(9), b_sig, char(9), b_qui, char(9), b_inf
      end do
   end subroutine emit_nan_dp_suite

   subroutine read_mesa_version(dir, ver)
      character(len=*), intent(in) :: dir
      character(len=*), intent(out) :: ver
      integer :: u, st
      ver = 'r26.4.1'
      if (len_trim(dir) == 0) return
      open(newunit=u, file=trim(dir)//'/data/version_number', status='old', action='read', iostat=st)
      if (st == 0) then
         read(u, '(A)', iostat=st) ver
         close(u)
         if (len_trim(ver) == 0) ver = 'r26.4.1'
      end if
   end subroutine read_mesa_version

end program gen_utils_dict_oracles
