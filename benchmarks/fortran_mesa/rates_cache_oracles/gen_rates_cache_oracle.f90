! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 oracle for the rate-table cache and the state that table
! creation leaves behind (#1656). Two nets are defined in turn from the same
! net file, as two stars of one run do; for each net the program writes the
! reaction order (g% reaction_id), the approx21 rate positions of module
! net_approx21 (shared by all handles), and every nonzero entry of the
! lazily filled caches reverse_reaction_id, reaction_is_reverse,
! reaction_reaclib_lo and reaction_reaclib_hi of rates_def. Run once with an
! empty rates cache (tables created) and once with the cache that run wrote
! (tables read); the two outputs differ exactly where MESA's results depend
! on the cache state.
! Usage: gen_rates_cache_oracle <out.tsv> <net file> <rates cache dir> <label>

program gen_rates_cache_oracle
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_lib, only: chem_init
   use rates_def
   use rates_lib, only: rates_init, rates_warning_init
   use net_def, only: Net_General_Info, get_net_ptr
   use net_lib, only: net_init, alloc_net_handle, net_start_def, read_net_file, &
      net_finish_def, net_setup_tables
   use net_approx21, only: rate_id, approx21_num_mesa_reactions_co56
   implicit none

   character(len=512) :: mesa_dir, out_path, net_file, cache_dir, label, sdk_ver
   integer :: ierr, u, k
   character(len=1) :: tag(2) = ['A', 'B']

   call get_command_argument(1, out_path)
   call get_command_argument(2, net_file)
   call get_command_argument(3, cache_dir)
   call get_command_argument(4, label)
   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'

   ierr = 0
   call const_init(trim(mesa_dir), ierr)
   if (ierr /= 0) error stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) error stop 'chem_init failed'
   ! star's defaults (star/private/star_private_def.f90:481-489)
   call rates_init('reactions.list', '', 'rate_tables', .false., .false., '', '', &
      trim(cache_dir), ierr)
   if (ierr /= 0) error stop 'rates_init failed'
   call rates_warning_init(.false., 10.0_dp)
   call net_init(ierr)
   if (ierr /= 0) error stop 'net_init failed'

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) error stop 'failed to open output file'
   write(u, '(A)') '# SPYRES MESA 26.4.1 rate-table cache state oracle (#1656)'
   write(u, '(A)') '# mesa_version: r26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# cache: ' // trim(label) // '; net file: ' // trim(net_file)

   call dump_lazy('init')
   do k = 1, 2
      call define_net(tag(k))
      call dump_lazy(tag(k))
   end do
   close(u)

contains

   subroutine define_net(t)
      character(len=1), intent(in) :: t
      integer :: h, i, ierr1
      type (Net_General_Info), pointer :: g
      ierr1 = 0
      h = alloc_net_handle(ierr1)
      if (ierr1 /= 0) error stop 'alloc_net_handle failed'
      call net_start_def(h, ierr1)
      call read_net_file(trim(net_file), h, ierr1)
      if (ierr1 /= 0) error stop 'read_net_file failed'
      call net_finish_def(h, ierr1)
      if (ierr1 /= 0) error stop 'net_finish_def failed'
      call net_setup_tables(h, '', ierr1)
      if (ierr1 /= 0) error stop 'net_setup_tables failed'
      call get_net_ptr(h, g, ierr1)
      do i = 1, g% num_reactions
         write(u, '(A)') 'order' // char(9) // t // char(9) // itoa(i) // char(9) // &
            trim(reaction_Name(g% reaction_id(i)))
      end do
      if (g% doing_approx21) then
         do i = 1, approx21_num_mesa_reactions_co56
            if (rate_id(i) > 0) write(u, '(A)') 'a21' // char(9) // t // char(9) // &
               itoa(i) // char(9) // trim(reaction_Name(rate_id(i)))
         end do
      end if
   end subroutine define_net

   subroutine dump_lazy(stage)
      character(len=*), intent(in) :: stage
      integer :: ir
      do ir = 1, rates_reaction_id_max
         if (reverse_reaction_id(ir) /= 0 .or. reaction_is_reverse(ir) /= 0 .or. &
               reaction_reaclib_lo(ir) /= 0 .or. reaction_reaclib_hi(ir) /= 0) then
            write(u, '(A)') 'lazy' // char(9) // trim(stage) // char(9) // &
               trim(reaction_Name(ir)) // char(9) // rname(reverse_reaction_id(ir)) // &
               char(9) // itoa(reaction_is_reverse(ir)) // char(9) // &
               itoa(reaction_reaclib_lo(ir)) // char(9) // itoa(reaction_reaclib_hi(ir))
         end if
      end do
   end subroutine dump_lazy

   function rname(ir) result(s)
      integer, intent(in) :: ir
      character(len=:), allocatable :: s
      if (ir > 0) then
         s = trim(reaction_Name(ir))
      else
         s = itoa(ir)
      end if
   end function rname

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

end program gen_rates_cache_oracle
