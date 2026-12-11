! Stand-alone calls of MESA 26.4.1's srdist on stored models (#171).
!
! No MESA 26.4.1 test case redistributes a stored model: astero_adipls
! reads redistrb.c.pruned.in at start-up but its run_star_extras.f90
! passes do_restribute_mesh = .false. on every later call. This driver
! makes the calls astero/private/adipls_support.f90 would make with
! do_redistribute_mesh = .true. (release 26.4.1, commit c8c2026), against
! the ADIPLS library MESA builds (lib/libadipls.a):
!
!   setup_redist: read nn_redist, rewind, istdin = unit, i_inout = 0,
!     i_paramset = 1, isprtp = 0, call srdist on empty arrays (istdou and
!     istdpr are 6, as blstio sets them);
!   then, for every model file given (run_adipls with first_time =
!     .false.): close and reopen unit 29 (alloc_iounit's unit in the MESA
!     runs) on adipls.stdout, istdou = istdpr = 29, and call srdist on the
!     stored arrays with nn_new = nn_redist (redist_amdl).
!
! After call k the files srdist leaves in the working directory
! (adipls.stdout, ttt.redistrb.out, ttt.adimesh, ttt.xsi1, ttt.xsi2,
! fort.99 when present) are copied to call_<k>/, and the new model is
! written to call_<k>/redist.bin in the layout of the model files.
!
! Usage:
!   srdist_oracle_driver <redistrb.c.pruned.in> [<model file>...]
!
! With the environment variable SRDIST_PARAM_ISTDPR set to a unit number,
! istdpr is set to it before the parameter call, which then reconnects
! that unit to ttt.redistrb.out (srdist.c.d.f:82-87). Astero never does
! this (blstio's istdpr = 6 holds at its parameter call); it gives that
! branch an oracle.
!
! Model file: stream, int32 nn, int32 iaa (= 10), then data(8), x(nn),
! aa(10, nn) as float64 (the call_NNNNNN.amdl.bin files of the
! mesa_adipls_captures bundle, which hold the store_amdl output).
!
! Run it in an empty scratch directory: it writes into the current one.

program srdist_oracle_driver
   implicit none
   integer, parameter :: dp = kind(1d0), i8 = selected_int_kind(18)
   integer, parameter :: ivarmd = 6, iaa_arg = 10, iounit_dev_null = 29
   common/cstdio/ istdin, istdou, istdpr, istder
   integer :: istdin, istdou, istdpr, istder
   ! The full size of common/comgrp/ as setups_adi declares it
   ! (setups_adi.c.d.f:35, nnmax = 20000): srdist declares omgrtp(1) and
   ! writes omgrtp(1:nh) (srdist.c.d.f:1087-1091), and MESA links
   ! setups_adi, which this driver does not call.
   common/comgrp/ isprtp, irotcp, omgrtp(20000)
   integer :: isprtp, irotcp
   real(dp) :: omgrtp

   character(len=1024) :: f_redist, f_model, dir
   integer :: i_paramset, ierr_param, i_inout, nn, nn_arg_0, nn_redist, nn_new
   integer :: u_in, k, nargs, pr_len, pr_stat
   character(len=32) :: pr_env
   logical :: opened, u99
   real(dp), allocatable :: x(:), aa(:,:), x_new(:), aa_new(:,:)
   real(dp) :: data(8), data_arg(8), x_arg0(0), aa_arg0(0,0)

   nargs = command_argument_count()
   if (nargs < 1) stop 'usage: srdist_oracle_driver <redistrb.c.pruned.in> [<model>...]'
   call get_command_argument(1, f_redist)

   ! setup_redist (adipls_support.f90:466-533)
   data_arg = 0
   nn_arg_0 = 0
   open(newunit=u_in, file=trim(f_redist), action='read', status='old')
   read(u_in, *) nn_redist
   rewind(u_in)
   istdin = u_in
   i_inout = 0
   i_paramset = 1
   ierr_param = 0
   isprtp = 0
   call get_environment_variable('SRDIST_PARAM_ISTDPR', pr_env, pr_len, pr_stat)
   if (pr_stat == 0 .and. pr_len > 0) read(pr_env, *) istdpr
   call srdist(i_paramset, ierr_param, i_inout, &
      x_arg0, aa_arg0, data_arg, x_arg0, aa_arg0, &
      nn_arg_0, nn_arg_0, ivarmd, iaa_arg, iaa_arg)
   close(u_in)
   if (ierr_param < 0) stop 'first call to srdist failed'

   opened = .false.
   do k = 2, nargs
      call get_command_argument(k, f_model)
      ! run_adipls (adipls_support.f90:365-382)
      if (opened) close(iounit_dev_null)
      open(unit=iounit_dev_null, file='adipls.stdout')
      opened = .true.
      istdou = iounit_dev_null
      istdpr = iounit_dev_null
      ! store_model_for_adipls, redist_amdl (adipls_support.f90:304-325)
      call read_xaa(trim(f_model), nn, data, x, aa)
      nn_new = nn_redist
      if (allocated(x_new)) deallocate(x_new, aa_new)
      allocate(aa_new(iaa_arg, nn_new), x_new(nn_new))
      ! astero allocates these without setting them, and srdist leaves some
      ! cells unset (an(6:7, 1), row 7 inside a discontinuity region, rows
      ! 8-10). A quiet NaN (the bits of Rust's f64::NAN) makes them show
      ! in the references instead of whatever the heap held.
      aa_new = transfer(int(z'7FF8000000000000', i8), 1.0_dp)
      x_new = aa_new(1, 1)
      ierr_param = 0
      call srdist(i_paramset, ierr_param, i_inout, &
         x, aa, data, x_new, aa_new, &
         nn, nn_new, ivarmd, iaa_arg, iaa_arg)
      inquire(unit=99, opened=u99)
      if (u99) flush(99)
      write(dir, '(a,i3.3)') 'call_', k - 1
      call execute_command_line('mkdir -p '//trim(dir)//' && for f in adipls.stdout ttt.redistrb.out ttt.adimesh ttt.xsi1 ttt.xsi2 fort.99; do [ -e $f ] && cp $f '//trim(dir)//'/; done; true')
      call write_xaa(trim(dir)//'/redist.bin', nn_new, data, x_new, aa_new)
      write(*, '(a,i0,a,i0)') 'srdist call ', k - 1, ' ierr_param = ', ierr_param
      if (ierr_param < 0) stop 'srdist failed'
   end do

contains

   subroutine read_xaa(fname, nn, data, x, aa)
      character(len=*), intent(in) :: fname
      integer, intent(out) :: nn
      real(dp), intent(out) :: data(8)
      real(dp), allocatable, intent(inout) :: x(:), aa(:,:)
      integer :: u
      integer(4) :: hdr(2)
      open(newunit=u, file=fname, access='stream', form='unformatted', &
         status='old', action='read')
      read(u) hdr
      if (hdr(2) /= 10) stop 'read_xaa: expected iaa = 10'
      if (allocated(x)) deallocate(x, aa)
      allocate(x(hdr(1)), aa(10, hdr(1)))
      read(u) data, x, aa
      close(u)
      nn = hdr(1)
   end subroutine read_xaa

   subroutine write_xaa(fname, nn, data, x, aa)
      character(len=*), intent(in) :: fname
      integer, intent(in) :: nn
      real(dp), intent(in) :: data(8), x(:), aa(:,:)
      integer :: u
      open(newunit=u, file=fname, access='stream', form='unformatted', &
         status='replace', action='write')
      write(u) int(nn, 4), 10_4
      write(u) data, x(1:nn), aa(:, 1:nn)
      close(u)
   end subroutine write_xaa

end program srdist_oracle_driver
