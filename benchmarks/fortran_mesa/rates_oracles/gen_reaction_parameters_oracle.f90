! SPDX-License-Identifier: GPL-3.0-or-later
! Dump the arrays `read_reaction_parameters` (rates/private/rates_initialize.f90)
! fills from `reactions.list`, as left by `rates_init` in MESA 26.4.1 (#1301).
! One row per reaction id; doubles are written as IEEE-754 hex.

program gen_reaction_parameters_oracle
   use, intrinsic :: iso_fortran_env, only: int64
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use rates_lib, only: rates_init
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, ec_states, ec_trans
   integer :: ierr, u, ir, k

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_reaction_parameters_oracle.tsv'
   end if

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   ec_states = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.states'
   ec_trans = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.transitions'
   call rates_init('reactions.list', '', 'rate_tables', .true., .true., &
      trim(ec_states), trim(ec_trans), '', ierr)
   if (ierr /= 0) stop 'rates_init failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 reaction parameters (reactions.list) oracle (#1301)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# rates_reaction_id_max: ' // itoa(rates_reaction_id_max)
   write(u, '(A)') 'id' // char(9) // 'name' // char(9) // 'category' // char(9) // &
      'ye_exp' // char(9) // 'rho_exp' // char(9) // 'inputs' // char(9) // &
      'outputs' // char(9) // 'screening' // char(9) // 'weak_info' // char(9) // &
      'std_q_hex' // char(9) // 'std_qneu_hex' // char(9) // 'weak_lowt_hex' // char(9) // 'info'
   do ir = 1, rates_reaction_id_max
      write(u, '(A)') itoa(ir) // char(9) // trim(reaction_Name(ir)) // char(9) // &
         itoa(reaction_categories(ir)) // char(9) // &
         itoa(reaction_ye_rho_exponents(1,ir)) // char(9) // &
         itoa(reaction_ye_rho_exponents(2,ir)) // char(9) // &
         ilist(reaction_inputs(:,ir)) // char(9) // &
         ilist(reaction_outputs(:,ir)) // char(9) // &
         ilist(reaction_screening_info(:,ir)) // char(9) // &
         ilist(weak_reaction_info(:,ir)) // char(9) // &
         to_hex(std_reaction_Qs(ir)) // char(9) // &
         to_hex(std_reaction_neuQs(ir)) // char(9) // &
         to_hex(weak_lowT_rate(ir)) // char(9) // trim(reaction_Info(ir))
   end do
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rates_reaction_id_max, ' reaction parameter rows.'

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
      integer :: i
      s = itoa(a(1))
      do i = 2, size(a)
         s = s // ',' // itoa(a(i))
      end do
   end function ilist

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: iu, io
      ver = 'unknown'
      open(newunit=iu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=io)
      if (io == 0) then
         read(iu, '(A)', iostat=io) ver
         close(iu)
      end if
   end subroutine read_ver

end program gen_reaction_parameters_oracle
