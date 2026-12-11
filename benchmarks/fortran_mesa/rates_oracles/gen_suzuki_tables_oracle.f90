! SPDX-License-Identifier: GPL-3.0-or-later
! Dump the `suzuki_tables` module state that `private_load_suzuki_tables`
! of MESA 26.4.1 builds from data/rates_data/suzuki/Suzuki2016.h5 (#1616):
! per reaction the names, the (whole-array) nuclide ids, the dictionary
! lookup, the flags, the axes in full, and for each of the 12 data columns
! a bitwise digest plus four sample values. The digest of a column is the
! XOR over its elements (Fortran order) of the IEEE-754 bits rotated left
! by mod(position, 64), with position the 0-based element offset.
! Usage: gen_suzuki_tables_oracle <out.tsv>. Doubles are IEEE-754 hex.

program gen_suzuki_tables_oracle
   use, intrinsic :: iso_fortran_env, only: int64
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use utils_lib, only: integer_dict_lookup
   use suzuki_tables
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver
   integer :: ierr, u, i, k, it, ir, n, idx, nT, nR
   character(len=2*iso_name_length+1) :: key
   integer(int64) :: dig

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_command_argument(1, out_path)
   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call private_load_suzuki_tables(ierr)
   if (ierr /= 0) stop 'private_load_suzuki_tables failed'

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 suzuki_tables state oracle (#1616)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   n = size(suzuki_reactions_tables)
   write(u, '(A)') 'count' // char(9) // itoa(n)
   do i = 1, n
      call create_weak_dict_key(suzuki_lhs_nuclide_name(i), suzuki_rhs_nuclide_name(i), key)
      call integer_dict_lookup(suzuki_reactions_dict, key, idx, ierr)
      if (ierr /= 0) idx = -1
      write(u, '(A)') 'rxn' // char(9) // itoa(i) // char(9) // trim(suzuki_lhs_nuclide_name(i)) // &
         char(9) // trim(suzuki_rhs_nuclide_name(i)) // char(9) // itoa(suzuki_lhs_nuclide_id(i)) // &
         char(9) // itoa(suzuki_rhs_nuclide_id(i)) // char(9) // itoa(idx)
      select type (t => suzuki_reactions_tables(i)% t)
      type is (suzuki_rate_table)
         nT = t% num_T
         nR = t% num_lYeRho
         write(u, '(A)') 'flags' // char(9) // itoa(i) // char(9) // ltoa(t% has_capture_data) // &
            char(9) // ltoa(t% has_decay_data)
         write(u, '(A)') 'logTs' // char(9) // itoa(i) // char(9) // hexlist(t% logTs)
         write(u, '(A)') 'lYeRhos' // char(9) // itoa(i) // char(9) // hexlist(t% lYeRhos)
         do k = 1, 12
            dig = 0_int64
            do ir = 1, nR
               do it = 1, nT
                  idx = (it - 1) + nT*(ir - 1)
                  dig = ieor(dig, ishftc(transfer(t% data(1, it, ir, k), 0_int64), mod(idx, 64)))
               end do
            end do
            write(u, '(A)') 'col' // char(9) // itoa(i) // char(9) // itoa(k) // char(9) // &
               hex64(dig) // char(9) // to_hex(t% data(1, 1, 1, k)) // ',' // &
               to_hex(t% data(1, nT, 1, k)) // ',' // to_hex(t% data(1, 1, nR, k)) // ',' // &
               to_hex(t% data(1, (nT + 1)/2, (nR + 1)/2, k))
         end do
      class default
         stop 'unexpected table class'
      end select
   end do
   close(u)

contains

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

   function ltoa(l) result(s)
      logical, intent(in) :: l
      character(len=1) :: s
      s = merge('T', 'F', l)
   end function ltoa

   function hex64(b) result(h)
      integer(int64), intent(in) :: b
      character(len=18) :: h
      write(h, '("0x", Z16.16)') b
   end function hex64

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      h = hex64(transfer(x, 0_int64))
   end function to_hex

   function hexlist(a) result(s)
      real(dp), intent(in) :: a(:)
      character(len=:), allocatable :: s
      integer :: m
      s = to_hex(a(1))
      do m = 2, size(a)
         s = s // ',' // to_hex(a(m))
      end do
   end function hexlist

end program gen_suzuki_tables_oracle
