! SPDX-License-Identifier: GPL-3.0-or-later
! Dump the `rates_def` module state that `rates_init` of MESA 26.4.1 builds
! from the `rates_data` fixture of crates/spyres-rates/tests/data/rates_state
! (#1616): reaction arrays and dictionaries, weak tables and their
! dictionary, weak_info.list, the extracted REACLIB table with
! `compute_rev_ratio` output, and the dictionary lookups of `reaclib_index`
! and `reaclib_reverse` (weak table data in full for tables 1, 2 and the
! last two). The run also writes MESA's own rates caches
! (`jina_reaclib.bin`, `weakreactions.bin`) into <cache dir>.
! Usage: gen_rates_state_oracle <out.tsv> <cache dir>, with MESA_DIR naming a
! tree whose data/rates_data is the fixture. Doubles are IEEE-754 hex.

program gen_rates_state_oracle
   use, intrinsic :: iso_fortran_env, only: int64
   use chem_def, only: npart
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use rates_lib, only: rates_init
   use reaclib_input, only: nreaclib
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, cdir
   integer :: ierr, u, i, ii, j, k
   character(len=2*iso_name_length+1) :: key

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_command_argument(1, out_path)
   call get_command_argument(2, cdir)
   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call rates_init('../../reactions.list', '../../reaclib_excerpt', 'rate_tables', &
      .false., .false., '', '', trim(cdir), ierr)
   if (ierr /= 0) stop 'rates_init failed'

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 rates_def state oracle (#1616)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') 'count' // char(9) // 'rates_reaction_id_max' // char(9) // itoa(rates_reaction_id_max)
   write(u, '(A)') 'count' // char(9) // 'num_weak_reactions' // char(9) // itoa(num_weak_reactions)
   write(u, '(A)') 'count' // char(9) // 'num_weak_info_list_reactions' // char(9) // &
      itoa(num_weak_info_list_reactions)
   write(u, '(A)') 'count' // char(9) // 'nreaclib' // char(9) // itoa(nreaclib)
   write(u, '(A)') 'count' // char(9) // 'nreactions' // char(9) // itoa(reaclib_rates% nreactions)
   write(u, '(A)') 'count' // char(9) // 'num_from_weaklib' // char(9) // itoa(reaclib_rates% num_from_weaklib)
   write(u, '(A)') 'count' // char(9) // 'nrattab' // char(9) // itoa(nrattab)
   write(u, '(A)') 'real' // char(9) // 'reaclib_min_T9' // char(9) // to_hex(reaclib_min_T9)
   write(u, '(A)') 'real' // char(9) // 'rattab_tstp' // char(9) // to_hex(rattab_tstp)

   do i = 1, rates_reaction_id_max
      write(u, '(A)') 'reaction' // char(9) // itoa(i) // char(9) // trim(reaction_Name(i)) // &
         char(9) // itoa(get_rates_reaction_id(reaction_Name(i))) // char(9) // trim(reaction_Info(i)) // &
         char(9) // itoa(reaction_categories(i)) // char(9) // ilist(reaction_inputs(:,i)) // &
         char(9) // ilist(reaction_outputs(:,i)) // char(9) // ilist(reaction_screening_info(:,i)) // &
         char(9) // ilist(weak_reaction_info(:,i)) // char(9) // ilist(reaction_ye_rho_exponents(:,i)) // &
         char(9) // to_hex(std_reaction_Qs(i)) // char(9) // to_hex(std_reaction_neuQs(i)) // &
         char(9) // to_hex(weak_lowT_rate(i))
   end do

   do i = 1, num_weak_info_list_reactions
      write(u, '(A)') 'weak_info' // char(9) // itoa(i) // char(9) // to_hex(weak_info_list_halflife(i)) // &
         char(9) // to_hex(weak_info_list_Qneu(i))
   end do

   do i = 1, num_weak_reactions
      call create_weak_dict_key(weak_lhs_nuclide_name(i), weak_rhs_nuclide_name(i), key)
      write(u, '(A)') 'weak' // char(9) // itoa(i) // char(9) // trim(weak_lhs_nuclide_name(i)) // &
         char(9) // trim(weak_rhs_nuclide_name(i)) // char(9) // itoa(weak_lhs_nuclide_id(i)) // &
         char(9) // itoa(weak_rhs_nuclide_id(i)) // char(9) // itoa(weak_reaclib_id(i)) // &
         char(9) // itoa(do_get_weak_rate_id(weak_lhs_nuclide_name(i), weak_rhs_nuclide_name(i))) // &
         char(9) // itoa(do_get_weak_info_list_id(weak_lhs_nuclide_name(i), weak_rhs_nuclide_name(i)))
      associate (t => weak_reactions_tables(i)% t)
         write(u, '(A)') 'weak_axes' // char(9) // itoa(i) // char(9) // hexlist(t% T9s) // &
            char(9) // hexlist(t% lYeRhos)
         ! Full data(1:4,:,:,:) for the first two and last two tables only;
         ! data(1,:,:,:) of every table is in MESA's weakreactions.bin.
         if (i > 2 .and. i < num_weak_reactions - 1) cycle
         do ii = 1, 3
            do j = 1, t% num_lYeRho
               do k = 1, t% num_T9
                  write(u, '(A)') 'weak_data' // char(9) // itoa(i) // char(9) // itoa(ii) // &
                     char(9) // itoa(j) // char(9) // itoa(k) // char(9) // hexlist(t% data(:,k,j,ii))
               end do
            end do
         end do
      end associate
   end do

   do i = 1, reaclib_rates% nreactions
      write(u, '(A)') 'rate' // char(9) // itoa(i) // char(9) // itoa(reaclib_rates% chapter(i)) // &
         char(9) // trim(reaclib_rates% reaction_handle(i)) // char(9) // trim(reaclib_rates% reverse_handle(i)) // &
         char(9) // '[' // reaclib_rates% reaction_flag(i) // ']' // char(9) // itoa(reaclib_rates% category(i)) // &
         char(9) // ilist(reaclib_rates% pspecies(:,i)) // char(9) // to_hex(reaclib_rates% Q(i)) // &
         char(9) // to_hex(reaclib_rates% Qneu(i)) // char(9) // hexlist(reaclib_rates% coefficients(:,i)) // &
         char(9) // itoa(reaclib_index(reaclib_rates% reaction_handle(i))) // &
         char(9) // itoa(reaclib_reverse(reaclib_rates% reverse_handle(i)))
      write(u, '(A)') 'rev' // char(9) // itoa(i) // char(9) // to_hex(reaclib_rates% weak_mask(i)) // &
         char(9) // hexlist(reaclib_rates% inverse_coefficients(:,i)) // &
         char(9) // itoa(reaclib_rates% inverse_exp(i)) // &
         char(9) // hexlist(reaclib_rates% inverse_part(1:npart,i))
   end do
   close(u)
   write(*, '(A)') 'Wrote rates state oracle.'

contains

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

   function ilist(a) result(s)
      integer, intent(in) :: a(:)
      character(len=:), allocatable :: s
      integer :: m
      s = itoa(a(1))
      do m = 2, size(a)
         s = s // ',' // itoa(a(m))
      end do
   end function ilist

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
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

end program gen_rates_state_oracle
