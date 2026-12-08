! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 3: create_initial_model, pre_ms_model, init_model, and init oracle cases.

subroutine emit_init_models_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_create_initial_model_case(u, mdir, rdir)
   call emit_pre_ms_model_cases(u, mdir, rdir)
   call emit_zams_interp_cases(u, mdir, rdir)
end subroutine emit_init_models_cases

subroutine emit_create_initial_model_case(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, iu
   character(len=512) :: empty_inlist

   empty_inlist = trim(rdir) // '/cim_inlist'
   open(newunit=iu, file=trim(empty_inlist), status='replace', action='write', iostat=ierr)
   write(iu, '(A)') '&star_job'
   write(iu, '(A)') '/'
   write(iu, '(A)') '&kap'
   write(iu, '(A)') "   kap_lowT_prefix = 'lowT_Freedman11'"
   write(iu, '(A)') '/'
   write(iu, '(A)') '&controls'
   write(iu, '(A)') '/'
   close(iu)

   call alloc_star(id, ierr)
   call star_ptr(id, s, ierr)
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   s% job% mesa_dir = trim(mdir)
   s% inlist_fname = trim(empty_inlist)
   call starlib_init(s, ierr)
   call star_set_kap_and_eos_handles(id, ierr)
   call star_set_colors_handles(id, ierr)
   call star_setup(id, s% inlist_fname, ierr)

   s% initial_z = 1.0e-4_dp
   s% initial_y = 0.28_dp
   s% job% create_initial_model = .true.
   s% kap_rq% Zbase = 1.0e-4_dp
   call star_create_initial_model(id, &
      6.0e10_dp, 1.65e30_dp, 10.9_dp, 11.5_dp, 100, 1.0e-3_dp, 1.0e-3_dp, &
      3, .true., .false., '', 0, 0.05_dp, ierr)
   if (ierr == 0) then
      write(u, '(A,I0,A,I0,A,A,A,A)') 'CIM_HDR' // char(9), ierr, char(9), s% nz, char(9), &
         to_hex(s% mstar), char(9), to_hex(s% r(1))
      do k = 1, s% nz
         if (k <= 5 .or. k >= s% nz - 4 .or. mod(k, 40) == 0) then
            write(u, '(A,I0,A,A,A,A,A,A,A,A)') 'CIM_ZONE' // char(9), k, char(9), &
               to_hex(s% dq(k)), char(9), to_hex(s% lnd(k)), char(9), to_hex(s% lnT(k)), char(9), to_hex(s% lnR(k))
         end if
      end do
   else
      write(u, '(A,I0)') 'CIM_ERR' // char(9), ierr
   end if
   call free_star(id, ierr)
end subroutine emit_create_initial_model_case

subroutine emit_pre_ms_model_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, iu, icase
   real(dp) :: masses(2), tcs(2)
   character(len=512) :: empty_inlist

   masses = [1.0_dp, 15.0_dp]
   tcs = [5.0e5_dp, 9.0e5_dp]

   empty_inlist = trim(rdir) // '/prems_inlist'
   open(newunit=iu, file=trim(empty_inlist), status='replace', action='write', iostat=ierr)
   write(iu, '(A)') '&star_job'
   write(iu, '(A)') '/'
   write(iu, '(A)') '&controls'
   write(iu, '(A)') '/'
   close(iu)

   do icase = 1, 2
      call alloc_star(id, ierr)
      call star_ptr(id, s, ierr)
      call set_default_star_job_controls()
      call store_star_job_controls(s, ierr)
      s% job% mesa_dir = trim(mdir)
      s% inlist_fname = trim(empty_inlist)
      call starlib_init(s, ierr)
      call star_set_kap_and_eos_handles(id, ierr)
      call star_set_colors_handles(id, ierr)
      call star_setup(id, s% inlist_fname, ierr)

      s% initial_mass = masses(icase)
      s% mstar = masses(icase) * msun
      s% star_mass = masses(icase)
      s% xmstar = s% mstar
      s% initial_z = 0.02_dp
      s% initial_y = -1.0_dp
      s% job% create_pre_main_sequence_model = .true.
      s% job% pre_ms_relax_to_start_radiative_core = .false.
      s% kap_rq% Zbase = 0.02_dp

      call star_create_pre_ms_model(id, &
         tcs(icase), 0.0_dp, 0.0_dp, 3.7_dp, 3.5_dp, 3, .true., .false., '', 0, ierr)
      if (ierr == 0) then
         write(u, '(A,I0,A,I0,A,I0,A,A,A,A)') 'PMS_HDR' // char(9), icase, char(9), ierr, char(9), s% nz, char(9), &
            to_hex(s% mstar), char(9), to_hex(s% r(1))
         do k = 1, s% nz
            if (k <= 5 .or. k >= s% nz - 4 .or. mod(k, 40) == 0) then
               write(u, '(A,I0,A,I0,A,A,A,A,A,A,A,A)') 'PMS_ZONE' // char(9), icase, char(9), k, char(9), &
                  to_hex(s% dq(k)), char(9), to_hex(s% lnd(k)), char(9), to_hex(s% lnT(k)), char(9), to_hex(s% lnR(k))
            end if
         end do
      else
         write(u, '(A,I0,A,I0)') 'PMS_ERR' // char(9), icase, char(9), ierr
      end if
      call free_star(id, ierr)
   end do
end subroutine emit_pre_ms_model_cases

subroutine emit_zams_interp_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, icase, iu
   real(dp) :: zams_masses(4)
   character(len=512) :: empty_inlist, mod_file

   zams_masses = [0.05_dp, 1.0_dp, 1.5_dp, 150.0_dp]
   empty_inlist = trim(rdir) // '/zams_inlist'
   open(newunit=iu, file=trim(empty_inlist), status='replace', action='write', iostat=ierr)
   write(iu, '(A)') '&star_job'
   write(iu, '(A)') '/'
   write(iu, '(A)') '&controls'
   write(iu, '(A)') '/'
   close(iu)

   do icase = 1, 4
      call alloc_star(id, ierr)
      call star_ptr(id, s, ierr)
      call set_default_star_job_controls()
      call store_star_job_controls(s, ierr)
      s% job% mesa_dir = trim(mdir)
      s% inlist_fname = trim(empty_inlist)
      call starlib_init(s, ierr)
      call star_set_kap_and_eos_handles(id, ierr)
      call star_set_colors_handles(id, ierr)
      call star_setup(id, s% inlist_fname, ierr)
      s% initial_mass = zams_masses(icase)
      s% initial_z = 0.02_dp
      s% kap_rq% Zbase = 0.02_dp

      call load_zams_model(id, ierr)
      if (ierr == 0) then
         write(u, '(A,I0,A,I0,A,I0,A,A,A,A)') 'ZAMS_HDR' // char(9), icase, char(9), ierr, char(9), s% nz, char(9), &
            to_hex(s% initial_mass), char(9), to_hex(s% mstar)
         do k = 1, s% nz
            if (k <= 5 .or. k >= s% nz - 4 .or. mod(k, 40) == 0) then
               write(u, '(A,I0,A,I0,A,A,A,A,A,A)') 'ZAMS_ZONE' // char(9), icase, char(9), k, char(9), &
                  to_hex(s% dq(k)), char(9), to_hex(s% lnd(k)), char(9), to_hex(s% lnT(k))
            end if
         end do
      else
         write(u, '(A,I0,A,I0)') 'ZAMS_ERR' // char(9), icase, char(9), ierr
      end if
      if (icase == 2) then
         mod_file = trim(rdir) // '/zams_1m.mod'
         call star_write_model(id, mod_file, ierr)
         call load_saved_model(id, mod_file, ierr)
         write(u, '(A,I0,A,I0,A,A)') 'MOD_LOAD' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
      end if
      call free_star(id, ierr)
   end do
end subroutine emit_zams_interp_cases
