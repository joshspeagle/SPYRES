! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 hdf5io_t oracle for spyres-hdf5 (forum hdf5io_m.fypp, linked
! from the MESA build's libforum.a and the MESA SDK's libhdf5). For each
! row of cases.tsv it opens a fixture with hdf5io_t(file, OPEN_FILE_RO) and
! writes what MESA's reader returns: group/dataset/attribute names in
! hdf5io's order, or alloc_read_dset/alloc_read_attr results as IEEE-754
! hex (Fortran shape, then values in memory order).
program gen_hdf5io_oracles
   use forum_m, only: hdf5io_t, OPEN_FILE_RO, RD, RS, ID, IS
   implicit none
   character(len=4096) :: line, dir, outname
   character(len=512) :: fname, kind, path
   integer :: rank, ios, u_in, u_out, t1, t2, t3

   call get_command_argument(1, dir)
   call get_command_argument(2, outname)
   open(newunit=u_in, file='cases.tsv', status='old', action='read')
   open(newunit=u_out, file=trim(outname), status='replace', action='write')
   write(u_out, '(A)') '# MESA r26.4.1 forum hdf5io_t oracle for spyres-hdf5 (Z16.16 / Z8.8 hex)'
   write(u_out, '(A)') '# Columns: file<TAB>kind<TAB>path<TAB>shape<TAB>values'
   do
      read(u_in, '(A)', iostat=ios) line
      if (ios /= 0) exit
      if (line(1:1) == '#' .or. len_trim(line) == 0) cycle
      t1 = index(line, achar(9))
      t2 = t1 + index(line(t1+1:), achar(9))
      t3 = t2 + index(line(t2+1:), achar(9))
      fname = line(1:t1-1)
      kind = line(t1+1:t2-1)
      path = line(t2+1:t3-1)
      read(line(t3+1:), *) rank
      call do_case(trim(dir)//'/'//trim(fname), trim(fname), trim(kind), trim(path), rank)
   end do
   close(u_in)
   close(u_out)

contains

   subroutine open_group(hi, gpath, hg)
      type(hdf5io_t), intent(inout) :: hi
      character(*), intent(in) :: gpath
      type(hdf5io_t), intent(out) :: hg
      type(hdf5io_t) :: cur, nxt
      integer :: p, q
      character(len=:), allocatable :: rest
      cur = hi
      rest = gpath
      do
         if (len(rest) == 0) exit
         if (rest == '/') exit
         if (rest(1:1) == '/') then
            rest = rest(2:)
            cycle
         end if
         p = index(rest, '/')
         if (p == 0) then
            q = len(rest)
         else
            q = p - 1
         end if
         nxt = hdf5io_t(cur, rest(1:q))
         cur = nxt
         if (p == 0) then
            rest = ''
         else
            rest = rest(p+1:)
         end if
      end do
      hg = cur
   end subroutine open_group

   subroutine split(full, gpath, leaf)
      character(*), intent(in) :: full
      character(len=:), allocatable, intent(out) :: gpath, leaf
      integer :: p
      p = index(full, '/', back=.true.)
      if (p == 0) then
         gpath = '/'
         leaf = full
      else
         gpath = full(1:p-1)
         leaf = full(p+1:)
      end if
   end subroutine split

   logical function is_root(p)
      character(*), intent(in) :: p
      is_root = len_trim(p) == 0 .or. trim(p) == '/'
   end function is_root

   function join(names) result(s)
      character(*), intent(in) :: names(:)
      character(len=:), allocatable :: s
      integer :: i
      s = ''
      do i = 1, size(names)
         if (i > 1) s = s//','
         s = s//trim(names(i))
      end do
   end function join

   function shape_str(sh) result(s)
      integer, intent(in) :: sh(:)
      character(len=:), allocatable :: s
      character(len=32) :: b
      integer :: i
      s = ''
      do i = 1, size(sh)
         write(b, '(I0)') sh(i)
         if (i > 1) s = s//','
         s = s//trim(b)
      end do
      if (size(sh) == 0) s = '-'
   end function shape_str

   subroutine emit(fname, kind, path, sh, vals)
      character(*), intent(in) :: fname, kind, path, vals
      integer, intent(in) :: sh(:)
      write(u_out, '(A)') fname//achar(9)//kind//achar(9)//path//achar(9)// &
         shape_str(sh)//achar(9)//vals
   end subroutine emit

   function hex_rd(v) result(s)
      real(RD), intent(in) :: v(:)
      character(len=:), allocatable :: s
      character(len=16) :: b
      integer :: i
      s = ''
      do i = 1, size(v)
         write(b, '(Z16.16)') transfer(v(i), 0_ID)
         if (i > 1) s = s//','
         s = s//b
      end do
   end function hex_rd

   function hex_rs(v) result(s)
      real(RS), intent(in) :: v(:)
      character(len=:), allocatable :: s
      character(len=8) :: b
      integer :: i
      s = ''
      do i = 1, size(v)
         write(b, '(Z8.8)') transfer(v(i), 0_IS)
         if (i > 1) s = s//','
         s = s//b
      end do
   end function hex_rs

   function dec_id(v) result(s)
      integer(ID), intent(in) :: v(:)
      character(len=:), allocatable :: s
      character(len=24) :: b
      integer :: i
      s = ''
      do i = 1, size(v)
         write(b, '(I0)') v(i)
         if (i > 1) s = s//','
         s = s//trim(b)
      end do
   end function dec_id

   subroutine do_case(file, fname, kind, path, rank)
      character(*), intent(in) :: file, fname, kind, path
      integer, intent(in) :: rank
      type(hdf5io_t) :: hi, hg
      character(len=:), allocatable :: gpath, leaf
      character(len=:), allocatable :: gn(:), dn(:), an(:)
      integer :: p
      character(len=:), allocatable :: hg_path
      hi = hdf5io_t(file, OPEN_FILE_RO)
      if (kind == 'names') then
         hg_path = path
         call open_group(hi, path, hg)
         gn = hg%group_names()
         dn = hg%dset_names()
         an = hg%attr_names()
         call emit(fname, kind, path, [integer ::], &
            'groups='//join(gn)//';dsets='//join(dn)//';attrs='//join(an))
         if (.not. is_root(hg_path)) call hg%final()
      else if (kind(1:min(5,len(kind))) == 'attr_') then
         p = index(path, ':')
         hg_path = path(1:p-1)
         call open_group(hi, path(1:p-1), hg)
         call read_item(hg, fname, kind, path, path(p+1:), kind(6:), rank, .true.)
         if (.not. is_root(hg_path)) call hg%final()
      else
         call split(path, gpath, leaf)
         hg_path = gpath
         call open_group(hi, gpath, hg)
         call read_item(hg, fname, kind, path, leaf, kind, rank, .false.)
         if (.not. is_root(hg_path)) call hg%final()
      end if
      call hi%final()
   end subroutine do_case

   subroutine read_item(hg, fname, kind, path, name, ty, rank, is_attr)
      type(hdf5io_t), intent(inout) :: hg
      character(*), intent(in) :: fname, kind, path, name, ty
      integer, intent(in) :: rank
      logical, intent(in) :: is_attr
      real(RD), allocatable :: d0, d1(:), d2(:,:)
      real(RS), allocatable :: s0, s1(:), s2(:,:)
      integer(IS), allocatable :: i0, i1(:), i2(:,:)
      integer(ID), allocatable :: l0, l1(:), l2(:,:)
      complex(RD), allocatable :: c1(:)
      character(len=:), allocatable :: str1(:), str0
      integer :: slen, k
      integer(8), allocatable :: sh(:)
      select case (ty)
      case ('rd')
         select case (rank)
         case (0)
            if (is_attr) then; call hg%alloc_read_attr(name, d0); else; call hg%alloc_read_dset(name, d0); end if
            call emit(fname, kind, path, [integer ::], hex_rd([d0]))
         case (1)
            if (is_attr) then; call hg%alloc_read_attr(name, d1); else; call hg%alloc_read_dset(name, d1); end if
            call emit(fname, kind, path, shape(d1), hex_rd(d1))
         case (2)
            call hg%alloc_read_dset(name, d2)
            call emit(fname, kind, path, shape(d2), hex_rd(reshape(d2, [size(d2)])))
         end select
      case ('rs')
         select case (rank)
         case (0)
            call hg%alloc_read_dset(name, s0)
            call emit(fname, kind, path, [integer ::], hex_rs([s0]))
         case (1)
            call hg%alloc_read_dset(name, s1)
            call emit(fname, kind, path, shape(s1), hex_rs(s1))
         case (2)
            call hg%alloc_read_dset(name, s2)
            call emit(fname, kind, path, shape(s2), hex_rs(reshape(s2, [size(s2)])))
         end select
      case ('is')
         select case (rank)
         case (0)
            if (is_attr) then; call hg%alloc_read_attr(name, i0); else; call hg%alloc_read_dset(name, i0); end if
            call emit(fname, kind, path, [integer ::], dec_id([int(i0, ID)]))
         case (1)
            call hg%alloc_read_dset(name, i1)
            call emit(fname, kind, path, shape(i1), dec_id(int(i1, ID)))
         case (2)
            call hg%alloc_read_dset(name, i2)
            call emit(fname, kind, path, shape(i2), dec_id(int(reshape(i2, [size(i2)]), ID)))
         end select
      case ('id')
         select case (rank)
         case (0)
            call hg%alloc_read_dset(name, l0)
            call emit(fname, kind, path, [integer ::], dec_id([l0]))
         case (1)
            call hg%alloc_read_dset(name, l1)
            call emit(fname, kind, path, shape(l1), dec_id(l1))
         case (2)
            call hg%alloc_read_dset(name, l2)
            call emit(fname, kind, path, shape(l2), dec_id(reshape(l2, [size(l2)])))
         end select
      case ('cd')
         call hg%alloc_read_dset(name, c1)
         call emit(fname, kind, path, shape(c1), hex_rd([(real(c1(k), RD), aimag(c1(k)), k = 1, size(c1))]))
      case default
         ! sNN: fixed strings of length NN, hex of their bytes
         read(ty(2:), *) slen
         if (rank == 0) then
            allocate(character(len=slen) :: str0)
            call hg%read_attr(name, str0)
            call emit(fname, kind, path, [integer ::], hexstr(str0))
         else
            sh = hg%dset_shape(name)
            allocate(character(len=slen) :: str1(sh(1)))
            call hg%read_dset(name, str1)
            call emit(fname, kind, path, shape(str1), hexstrs(str1))
         end if
      end select
   end subroutine read_item

   function hexstr(s) result(r)
      character(*), intent(in) :: s
      character(len=:), allocatable :: r
      character(len=2) :: b
      integer :: i
      r = ''
      do i = 1, len(s)
         write(b, '(Z2.2)') iachar(s(i:i))
         r = r//b
      end do
   end function hexstr

   function hexstrs(s) result(r)
      character(*), intent(in) :: s(:)
      character(len=:), allocatable :: r
      integer :: i
      r = ''
      do i = 1, size(s)
         if (i > 1) r = r//','
         r = r//hexstr(s(i))
      end do
   end function hexstrs

end program gen_hdf5io_oracles
