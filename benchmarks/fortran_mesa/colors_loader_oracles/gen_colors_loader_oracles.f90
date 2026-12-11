! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 oracle for the colors file loaders (colors/private/colors_utils.f90):
! load_sed, load_vega_sed, load_filter and load_lookup_table on the fixtures in
! fixtures/, which exercise list-directed input (record spanning, nulls, slash,
! repeat counts, exponent forms) and the lookup-table column and default rules.
! Doubles are IEEE-754 hex. Only fixtures whose value pairs match the counted
! records are used, so every emitted array entry is defined.

program gen_colors_loader_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp
   use colors_utils, only: load_sed, load_vega_sed, load_filter, load_lookup_table
   implicit none

   character(len=512) :: out_path, sdk_ver, mesa_dir, mesa_ver, fflags_str
   integer :: u, ierr

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_colors_loader_oracles.tsv'
   end if
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 colors loader oracle (#1157)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') '# fflags: ' // trim(fflags_str)
   write(u, '(A)') '# columns: routine, fixture, n, values (pairs as x,y; lookup rows as [name]|logg|meta|teff)'

   call do_sed('sed_forms.txt')
   call do_sed('sed_slash_first.txt')
   call do_vega('vega_forms.csv')
   call do_filter('filter_header.dat')
   call do_filter('filter_no_header.dat')
   call do_lookup('lookup_forms.csv')
   call do_lookup('lookup_aliases.csv')

   close(u)
   write(*, '(A)') 'Wrote colors loader oracle TSV cleanly.'

contains

   subroutine emit_pairs(routine, fixture, x, y)
      character(len=*), intent(in) :: routine, fixture
      real(dp), intent(in) :: x(:), y(:)
      character(len=:), allocatable :: s
      integer :: i
      s = ''
      do i = 1, size(x)
         if (i > 1) s = s // ';'
         s = s // to_hex(x(i)) // ',' // to_hex(y(i))
      end do
      write(u, '(A)') routine // char(9) // fixture // char(9) // itoa(size(x)) // char(9) // s
   end subroutine emit_pairs

   subroutine do_sed(f)
      character(len=*), intent(in) :: f
      real(dp), allocatable :: w(:), fl(:)
      call load_sed('fixtures/' // f, 0, w, fl)
      call emit_pairs('load_sed', f, w, fl)
   end subroutine do_sed

   subroutine do_vega(f)
      character(len=*), intent(in) :: f
      real(dp), allocatable :: w(:), fl(:)
      call load_vega_sed('fixtures/' // f, w, fl)
      call emit_pairs('load_vega_sed', f, w, fl)
   end subroutine do_vega

   subroutine do_filter(f)
      character(len=*), intent(in) :: f
      real(dp), allocatable :: w(:), t(:)
      call load_filter('fixtures/' // f, w, t)
      call emit_pairs('load_filter', f, w, t)
   end subroutine do_filter

   subroutine do_lookup(f)
      character(len=*), intent(in) :: f
      REAL, allocatable :: tbl(:, :)
      character(len=100), allocatable :: names(:)
      real(dp), allocatable :: logg(:), meta(:), teff(:)
      character(len=:), allocatable :: s
      integer :: i
      call load_lookup_table('fixtures/' // f, tbl, names, logg, meta, teff)
      s = ''
      do i = 1, size(names)
         if (i > 1) s = s // ';'
         s = s // '[' // trim(names(i)) // ']|' // to_hex(logg(i)) // '|' // to_hex(meta(i)) // &
            '|' // to_hex(teff(i))
      end do
      write(u, '(A)') 'load_lookup_table' // char(9) // f // char(9) // itoa(size(names)) // char(9) // s
   end subroutine do_lookup

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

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

end program gen_colors_loader_oracles
