! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 binary64 hex, integer, and string parity reference vectors
! against compiled MESA 26.4.1 (`libchem.a` + `CRMATH`) for #1249 / #1151 / #1152.

program gen_chem_oracles
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp, mesa_data_dir
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND
   use chem_def
   use chem_lib
   use chem_isos_io, only: do_read_chem_isos, do_create_nuclides_dict
   use lodders_mod, only: read_lodders03_data, get_lodders03_isotopic_abundance
   use utils_lib, only: integer_dict_free
   implicit none

   character(len=512) :: mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver, orig_data_dir
   character(len=512) :: compiler
   integer :: ierr, u
   real(dp) :: qnan, pinf, ninf, nzero

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_chem_oracles.tsv'
   end if
   if (command_argument_count() >= 2) then
      call get_command_argument(2, scratch_dir)
   else
      scratch_dir = 'build/scratch_mesa'
   end if

   compiler = compiler_version()
   qnan = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
   pinf = transfer(int(Z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(Z'FFF0000000000000', int64), 0.0_dp)
   nzero = transfer(int(Z'8000000000000000', int64), 0.0_dp)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   orig_data_dir = mesa_data_dir
   call math_init()
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'

   write(u, '(A)') '# SPYRES MESA 26.4.1 chem parity oracle vectors (#1249, #1151, #1152)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# compiler: ' // trim(compiler)
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(MATH_BACKEND)
   write(u, '(A)') 'category	case_id	arg1	arg2	int_val	str_val	hex_bits	decimal'

   ! 1. Uninitialized state probes before chem_init
   call emit_uninit_probes(u)

   ! 2. Initialize built-in isotopes.data + lodders03.data + tables
   ierr = 0
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'

   call emit_catalog_rows(u)
   call emit_lookup_rows(u)
   call emit_naming_and_set_rows(u)
   call emit_partition_rows(u)
   call emit_lodders_and_ag89_rows(u)
   call emit_solar_scale_rows(u)
   call emit_m_div_h_rows(u)
   call emit_stable_mass_frac_rows(u)
   call emit_energetics_rows(u)
   call emit_composition_rows(u)

   ! 3. Custom isotopes.data & do_read_chem_isos edge cases using local scratch_dir
   call emit_custom_isotopes_io_rows(u, scratch_dir, orig_data_dir)

   ! Re-initialize cleanly and shut down
   mesa_data_dir = orig_data_dir
   chem_has_been_initialized = .false.
   ierr = 0
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'final chem_init failed'
   call chem_shutdown()

   close(u)
   write(*, '(A)') 'Wrote MESA 26.4.1 chem parity oracle table.'

contains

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

   pure function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   subroutine write_int_row(iu, cat, cid, a1, a2, ival, sval)
      integer, intent(in) :: iu, ival
      character(len=*), intent(in) :: cat, cid, a1, a2, sval
      write(iu, '(A,A,A,A,A,A,A,A,I0,A,A,A,A,A)') &
         trim(cat), char(9), trim(cid), char(9), a1, char(9), a2, char(9), &
         ival, char(9), sval, char(9), '-', char(9) // '-'
   end subroutine write_int_row

   subroutine write_fp_row(iu, cat, cid, a1, a2, ival, sval, val)
      integer, intent(in) :: iu, ival
      character(len=*), intent(in) :: cat, cid, a1, a2, sval
      real(dp), intent(in) :: val
      write(iu, '(A,A,A,A,A,A,A,A,I0,A,A,A,A,A,ES25.17E3)') &
         trim(cat), char(9), trim(cid), char(9), a1, char(9), a2, char(9), &
         ival, char(9), sval, char(9), to_hex(val), char(9), val
   end subroutine write_fp_row

   subroutine emit_uninit_probes(iu)
      integer, intent(in) :: iu
      integer :: id_val, ierr_loc
      real(dp) :: z_v, a_v, x_v, pct
      id_val = get_nuclide_index('h1')
      call write_int_row(iu, 'uninit', 'get_nuclide_index_h1', 'h1', '', id_val, '')
      id_val = chem_get_element_id('he')
      call write_int_row(iu, 'uninit', 'chem_get_element_id_he', 'he', '', id_val, '')
      call write_fp_row(iu, 'uninit', 'chem_Xsol_h1', 'h1', '', 0, '', chem_Xsol('h1'))
      call chem_get_solar('h1', z_v, a_v, x_v, ierr_loc)
      call write_fp_row(iu, 'uninit', 'chem_get_solar_h1', 'h1', '', ierr_loc, '', x_v)
      pct = lodders03_element_atom_percent('fe56')
      call write_fp_row(iu, 'uninit', 'lodders03_fe56', 'fe56', '', 0, '', pct)
      pct = get_lodders03_isotopic_abundance('fe56', ierr_loc)
      call write_fp_row(iu, 'uninit', 'get_lodders03_fe56', 'fe56', '', ierr_loc, '', pct)
   end subroutine emit_uninit_probes

   subroutine emit_catalog_rows(iu)
      integer, intent(in) :: iu
      integer :: k, cid
      character(len=16), parameter :: key_isos(18) = [ &
         character(len=16) :: 'neut', 'h1', 'prot', 'h2', 'he3', 'he4', 'c10', 'c12', &
         'n11', 'n14', 'o16', 'al26', 'al26-1', 'al26-2', 'fe56', 'cn336', 'xtra1', 'xtra2']
      character(len=32) :: lbl

      call write_int_row(iu, 'catalog_meta', 'num_chem_isos', '', '', num_chem_isos, '')
      call write_fp_row(iu, 'catalog_meta', 'del_Mp', '', '', 0, '', del_Mp)
      call write_fp_row(iu, 'catalog_meta', 'del_Mn', '', '', 0, '', del_Mn)

      do k = 1, size(key_isos)
         cid = get_nuclide_index(trim(key_isos(k)))
         call write_int_row(iu, 'nuclide', trim(key_isos(k)), 'chem_id', '', cid, trim(chem_isos% name(cid)))
         call write_int_row(iu, 'nuclide', trim(key_isos(k)), 'Z', '', chem_isos% Z(cid), '')
         call write_int_row(iu, 'nuclide', trim(key_isos(k)), 'N', '', chem_isos% N(cid), '')
         call write_int_row(iu, 'nuclide', trim(key_isos(k)), 'isomeric_state', '', chem_isos% isomeric_state(cid), '')
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'W', '', cid, '', chem_isos% W(cid))
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'mass_excess', '', cid, '', chem_isos% mass_excess(cid))
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'binding_energy', '', cid, '', chem_isos% binding_energy(cid))
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'Z53', '', cid, '', chem_isos% Z53(cid))
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'pfcn_1', '', cid, '', chem_isos% pfcn(1, cid))
         call write_fp_row(iu, 'nuclide', trim(key_isos(k)), 'pfcn_24', '', cid, '', chem_isos% pfcn(24, cid))
      end do

      do k = 0, max_el_z
         write(lbl, '(I0)') k
         call write_int_row(iu, 'el_bounds', 'min_max_N', trim(lbl), '', element_min_N(k), '')
         call write_int_row(iu, 'el_bounds', 'max_N', trim(lbl), '', element_max_N(k), '')
      end do
   end subroutine emit_catalog_rows

   subroutine emit_lookup_rows(iu)
      integer, intent(in) :: iu
      integer :: k, cid
      character(len=32), parameter :: iso_queries(12) = [ &
         character(len=32) :: 'h1', 'h1   ', ' h1', ' h1 ', 'H1', 'neut', 'prot', 'al26-1', &
         'al26-1  ', 'al26_1', '', 'does_not_exist']
      character(len=32), parameter :: el_queries(10) = [ &
         character(len=32) :: 'h', 'he', 'he   ', ' he', ' he ', 'FE', 'Fe', 'neut', 'cn', 'unobtainium']
      character(len=32), parameter :: cat_queries(12) = [ &
         character(len=32) :: 'pp', 'pp   ', ' pp', '  pnhe4 ', 'pnhe4', 'photo', 'PP', 'other', &
         'ni56_co56', 'c_alpha_extra1234', 'ni56_co56_extra_', 'pp              X']

      do k = 1, size(iso_queries)
         cid = get_nuclide_index(iso_queries(k))
         call write_int_row(iu, 'lookup_iso', 'get_nuclide_index', iso_queries(k), '', cid, '')
         cid = chem_get_iso_id(iso_queries(k))
         call write_int_row(iu, 'lookup_iso', 'chem_get_iso_id', iso_queries(k), '', cid, '')
      end do

      do k = 1, size(el_queries)
         cid = chem_get_element_id(el_queries(k))
         call write_int_row(iu, 'lookup_el', 'chem_get_element_id', el_queries(k), '', cid, '')
      end do

      do k = 1, size(cat_queries)
         cid = category_id(cat_queries(k))
         call write_int_row(iu, 'lookup_cat', 'category_id', cat_queries(k), '', cid, '')
         cid = rates_category_id(cat_queries(k))
         call write_int_row(iu, 'lookup_cat', 'rates_category_id', cat_queries(k), '', cid, '')
      end do

      do k = 1, num_categories
         call write_int_row(iu, 'lookup_cat_all', trim(category_name(k)), '', '', category_id(category_name(k)), trim(category_name(k)))
      end do

      call write_int_row(iu, 'lookup_zn', 'zn_0_1', '0', '1', lookup_ZN(0, 1), '')
      call write_int_row(iu, 'lookup_zn', 'zn_1_0', '1', '0', lookup_ZN(1, 0), '')
      call write_int_row(iu, 'lookup_zn', 'zn_8_8', '8', '8', lookup_ZN(8, 8), '')
      call write_int_row(iu, 'lookup_zn', 'zn_26_30', '26', '30', lookup_ZN(26, 30), '')
      call write_int_row(iu, 'lookup_zn', 'zn_0_100', '0', '100', lookup_ZN(0, 100), '')
      call write_int_row(iu, 'lookup_zn', 'zn_200_200', '200', '200', lookup_ZN(200, 200), '')
      call write_int_row(iu, 'lookup_zn', 'iso_13_13_0', '13,13', '0', lookup_ZN_isomeric_state(13, 13, 0), '')
      call write_int_row(iu, 'lookup_zn', 'iso_13_13_1', '13,13', '1', lookup_ZN_isomeric_state(13, 13, 1), '')
      call write_int_row(iu, 'lookup_zn', 'iso_13_13_2', '13,13', '2', lookup_ZN_isomeric_state(13, 13, 2), '')
      call write_int_row(iu, 'lookup_zn', 'iso_13_13_3', '13,13', '3', lookup_ZN_isomeric_state(13, 13, 3), '')
   end subroutine emit_lookup_rows

   subroutine emit_naming_and_set_rows(iu)
      integer, intent(in) :: iu
      integer :: z1(3), a1(3), z2(2), a2(2), z3(4), a3(4)
      character(len=iso_name_length) :: s1(3), s2(2)
      character(len=long_name_length) :: l3(4)
      character(len=iso_name_length), allocatable :: set_names(:)
      type(nuclide_set), allocatable :: nset(:)
      character(len=16), parameter :: set_queries(10) = [ &
         character(len=16) :: 'o16', 'h1', '  h1  ', 'h1  ', 'al26', 'al26-1', 'H1', 'a1', 'h2', '123456789']
      integer :: k, idx_val
      character(len=16) :: c_buf

      z1 = [0, 13, 120]; a1 = [1, 26, 300]
      call generate_nuclide_names(z1, a1, s1)
      do k = 1, 3
         write(c_buf, '(I0,":",I0)') z1(k), a1(k)
         call write_int_row(iu, 'names_short', 'single', trim(c_buf), '', k, s1(k))
      end do

      z2 = [13, 13]; a2 = [26, 26]
      call generate_nuclide_names(z2, a2, s2)
      do k = 1, 2
         write(c_buf, '(I0,":",I0)') z2(k), a2(k)
         call write_int_row(iu, 'names_short', 'dual_al26', trim(c_buf), '', k, s2(k))
      end do

      z1 = [1, 26, -1]; a1 = [1, 56, 1]
      call generate_nuclide_names(z1, a1, s1)
      do k = 1, 3
         write(c_buf, '(I0,":",I0)') z1(k), a1(k)
         call write_int_row(iu, 'names_short', 'std_neg', trim(c_buf), '', k, s1(k))
      end do

      z3 = [0, 13, 13, 120]; a3 = [1, 26, 26, 300]
      call generate_long_nuclide_names(z3, a3, l3)
      do k = 1, 4
         write(c_buf, '(I0,":",I0)') z3(k), a3(k)
         call write_int_row(iu, 'names_long', 'dual_al26', trim(c_buf), '', k, trim(l3(k)))
      end do

      set_names = [character(len=iso_name_length) :: &
         'o16', 'h1', 'he4', 'c12', 'fe56', 'al26-1', 'al26', 'neut', '123456789', '  sp2   ']
      allocate(nset(size(set_names)))
      call generate_nuclide_set(set_names, nset)
      do k = 1, size(nset)
         write(c_buf, '(I0)') k
         call write_int_row(iu, 'nuclide_set', 'sorted', trim(c_buf), '', nset(k)% rank, nset(k)% nuclide)
      end do
      do k = 1, size(set_queries)
         idx_val = get_nuclide_index_in_set(trim(set_queries(k)), nset)
         call write_int_row(iu, 'nuclide_set', 'rank_in_set', set_queries(k), '', idx_val, '')
      end do
      deallocate(set_names, nset)

      set_names = [character(len=iso_name_length) :: 'c12', 'h1', 'c12', 'he4']
      allocate(nset(size(set_names)))
      call generate_nuclide_set(set_names, nset)
      idx_val = get_nuclide_index_in_set('c12', nset)
      call write_int_row(iu, 'nuclide_set', 'dup_c12', 'c12', '', idx_val, '')
      deallocate(set_names, nset)
   end subroutine emit_naming_and_set_rows

   subroutine emit_partition_rows(iu)
      integer, intent(in) :: iu
      integer :: k, idx_val
      real(dp) :: t9
      character(len=24) :: lbl

      do k = 1, npart
         write(lbl, '("grid_",I0)') k
         idx_val = get_partition_fcn_indx(Tpart(k))
         call write_fp_row(iu, 'pfcn_indx', trim(lbl), '', '', idx_val, '', Tpart(k))
         if (k > 1) then
            t9 = Tpart(k) - 1.0e-12_dp
            idx_val = get_partition_fcn_indx(t9)
            call write_fp_row(iu, 'pfcn_indx', trim(lbl)//'_minus', '', '', idx_val, '', t9)
         end if
      end do
      t9 = -1.0_dp; call write_fp_row(iu, 'pfcn_indx', 'neg1', '', '', get_partition_fcn_indx(t9), '', t9)
      t9 = 0.0_dp; call write_fp_row(iu, 'pfcn_indx', 'zero', '', '', get_partition_fcn_indx(t9), '', t9)
      t9 = 0.05_dp; call write_fp_row(iu, 'pfcn_indx', '0p05', '', '', get_partition_fcn_indx(t9), '', t9)
      t9 = 9.99_dp; call write_fp_row(iu, 'pfcn_indx', '9p99', '', '', get_partition_fcn_indx(t9), '', t9)
      t9 = 25.0_dp; call write_fp_row(iu, 'pfcn_indx', '25', '', '', get_partition_fcn_indx(t9), '', t9)
      call write_fp_row(iu, 'pfcn_indx', 'pinf', '', '', get_partition_fcn_indx(pinf), '', pinf)
      call write_fp_row(iu, 'pfcn_indx', 'ninf', '', '', get_partition_fcn_indx(ninf), '', ninf)
      call write_fp_row(iu, 'pfcn_indx', 'qnan', '', '', get_partition_fcn_indx(qnan), '', qnan)
   end subroutine emit_partition_rows

   subroutine emit_lodders_and_ag89_rows(iu)
      integer, intent(in) :: iu
      integer :: k, ierr_loc
      real(dp) :: z_v, a_v, x_v, pct
      character(len=24), parameter :: solar_queries(12) = [ &
         character(len=24) :: 'h1', 'p', 'd', 'd  ', ' d ', 'he4', 'c12', 'n14', 'o16', 'fe56', 'FE56', 'does_not_exist']

      call write_fp_row(iu, 'ag89', 'zsol', '', '', 0, '', zsol)
      call write_fp_row(iu, 'ag89', 'yesol', '', '', 0, '', yesol)

      do k = 1, size(solar_queries)
         x_v = chem_Xsol(solar_queries(k))
         call write_fp_row(iu, 'ag89', 'chem_Xsol', solar_queries(k), '', 0, '', x_v)
         call chem_get_solar(solar_queries(k), z_v, a_v, x_v, ierr_loc)
         call write_fp_row(iu, 'ag89', 'chem_get_solar_z', solar_queries(k), '', ierr_loc, '', z_v)
         call write_fp_row(iu, 'ag89', 'chem_get_solar_a', solar_queries(k), '', ierr_loc, '', a_v)
         call write_fp_row(iu, 'ag89', 'chem_get_solar_x', solar_queries(k), '', ierr_loc, '', x_v)
      end do

      do k = 1, solsiz
         pct = lodders03_element_atom_percent(trim(namsol(k)))
         call write_fp_row(iu, 'lodders03_all', trim(namsol(k)), '', '', k, '', pct)
      end do
      do k = 1, size(solar_queries)
         pct = lodders03_element_atom_percent(solar_queries(k))
         call write_fp_row(iu, 'lodders03_edge', solar_queries(k), 'fn', '', 0, '', pct)
         pct = get_lodders03_isotopic_abundance(solar_queries(k), ierr_loc)
         call write_fp_row(iu, 'lodders03_edge', solar_queries(k), 'raw', '', ierr_loc, '', pct)
      end do
   end subroutine emit_lodders_and_ag89_rows

   subroutine emit_solar_scale_rows(iu)
      integer, intent(in) :: iu
      integer :: z
      character(len=8) :: zbuf

      do z = 1, num_chem_elements
         write(zbuf, '(I0)') z
         call write_fp_row(iu, 'atomic_weight', 'element_atomic_weight', trim(zbuf), '', z, trim(chem_element_main_iso_name(z)), element_atomic_weight(z))
         call write_fp_row(iu, 'solar_zfrac', 'AG89', trim(zbuf), '', z, '', AG89_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'GN93', trim(zbuf), '', z, '', GN93_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'GS98', trim(zbuf), '', z, '', GS98_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'L03', trim(zbuf), '', z, '', L03_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'AGS05', trim(zbuf), '', z, '', AGS05_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'AGSS09', trim(zbuf), '', z, '', AGSS09_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'L09', trim(zbuf), '', z, '', L09_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'A09_Prz', trim(zbuf), '', z, '', A09_Prz_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'MB22_photospheric', trim(zbuf), '', z, '', MB22_photospheric_element_zfrac(z))
         call write_fp_row(iu, 'solar_zfrac', 'AAG21_photospheric', trim(zbuf), '', z, '', AAG21_photospheric_element_zfrac(z))
      end do
   end subroutine emit_solar_scale_rows

   subroutine emit_m_div_h_rows(iu)
      integer, intent(in) :: iu
      integer :: s
      real(dp) :: xsol, zsol_s, ysol_s, mh
      character(len=24) :: sbuf

      do s = 1, 10
         select case (s)
         case (AG89_zfracs); ysol_s = AG89_ysol; zsol_s = AG89_zsol
         case (GN93_zfracs); ysol_s = GN93_ysol; zsol_s = GN93_zsol
         case (GS98_zfracs); ysol_s = GS98_ysol; zsol_s = GS98_zsol
         case (L03_zfracs); ysol_s = L03_ysol; zsol_s = L03_zsol
         case (AGS05_zfracs); ysol_s = AGS05_ysol; zsol_s = AGS05_zsol
         case (AGSS09_zfracs); ysol_s = AGSS09_ysol; zsol_s = AGSS09_zsol
         case (L09_zfracs); ysol_s = L09_ysol; zsol_s = L09_zsol
         case (A09_Prz_zfracs); ysol_s = A09_Prz_ysol; zsol_s = A09_Prz_zsol
         case (MB22_photospheric_zfracs); ysol_s = MB22_photospheric_ysol; zsol_s = MB22_photospheric_zsol
         case (AAG21_photospheric_zfracs); ysol_s = AAG21_photospheric_ysol; zsol_s = AAG21_photospheric_zsol
         end select
         xsol = 1.0_dp - zsol_s - ysol_s
         write(sbuf, '("scale_",I0,"_solar")') s
         mh = chem_M_div_h(xsol, zsol_s, s)
         call write_fp_row(iu, 'm_div_h', trim(sbuf), to_hex(xsol), to_hex(zsol_s), s, '', mh)
         write(sbuf, '("scale_",I0,"_10x")') s
         mh = chem_M_div_h(xsol, 10.0_dp * zsol_s, s)
         call write_fp_row(iu, 'm_div_h', trim(sbuf), to_hex(xsol), to_hex(10.0_dp * zsol_s), s, '', mh)
      end do

      ! IEEE edge inputs on GS98 (zfrac_choice = 3)
      call emit_mh_edge(iu, 'gs98_z_zero', 0.7_dp, 0.0_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_zero', 0.0_dp, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_both_zero', 0.0_dp, 0.0_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_neg', -0.1_dp, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_z_neg', 0.7_dp, -0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_nzero', nzero, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_z_nzero', 0.7_dp, nzero, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_nan', qnan, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_z_nan', 0.7_dp, qnan, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_pinf', pinf, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_x_ninf', ninf, 0.02_dp, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_z_pinf', 0.7_dp, pinf, GS98_zfracs)
      call emit_mh_edge(iu, 'gs98_z_ninf', 0.7_dp, ninf, GS98_zfracs)
   end subroutine emit_m_div_h_rows

   subroutine emit_mh_edge(iu, cid, x, z, sc)
      integer, intent(in) :: iu, sc
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: x, z
      real(dp) :: res
      res = chem_M_div_h(x, z, sc)
      call write_fp_row(iu, 'm_div_h_edge', cid, to_hex(x), to_hex(z), sc, '', res)
   end subroutine emit_mh_edge

   subroutine emit_stable_mass_frac_rows(iu)
      integer, intent(in) :: iu
      call emit_decay_case(iu, 'ni56', ['ni56'], [1.0_dp])
      call emit_decay_case(iu, 'be8_bug', ['be8'], [1.0_dp])
      call emit_decay_case(iu, 'k40', ['k40'], [1.0_dp])
      call emit_decay_case(iu, 'cl40', ['cl40'], [1.0_dp])
      call emit_decay_case(iu, 'sc40', ['sc40'], [1.0_dp])
      call emit_decay_case(iu, 'cl36', ['cl36'], [1.0_dp])
      call emit_decay_case(iu, 'sc46', ['sc46'], [1.0_dp])
      call emit_decay_case(iu, 'sc48', ['sc48'], [1.0_dp])
      call emit_decay_case(iu, 'mn54', ['mn54'], [1.0_dp])
      call emit_decay_case(iu, 'co58', ['co58'], [1.0_dp])
      call emit_decay_case(iu, 'cu64', ['cu64'], [1.0_dp])
      call emit_decay_case(iu, 'ga70', ['ga70'], [1.0_dp])
      call emit_decay_case(iu, 'as74', ['as74'], [1.0_dp])
      call emit_decay_case(iu, 'as76', ['as76'], [1.0_dp])
      call emit_decay_case(iu, 'br78', ['br78'], [1.0_dp])
      call emit_decay_case(iu, 'br80', ['br80'], [1.0_dp])
      call emit_decay_case(iu, 'br82', ['br82'], [1.0_dp])
      call emit_decay_case(iu, 'rb84', ['rb84'], [1.0_dp])
      call emit_decay_case(iu, 'mix_multi', ['h1  ', 'be8 ', 'ni56', 'c12 ', 'mn54'], [0.5_dp, 0.1_dp, 0.2_dp, 0.15_dp, 0.05_dp])
      call emit_decay_case(iu, 'zero_sum', ['fe56'], [0.0_dp])
   end subroutine emit_stable_mass_frac_rows

   subroutine emit_decay_case(iu, cid, names, abun_in)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: cid
      character(len=*), intent(in) :: names(:)
      real(dp), intent(in) :: abun_in(:)
      integer :: cids(size(names)), k
      real(dp) :: out(solsiz)

      do k = 1, size(names)
         cids(k) = get_nuclide_index(trim(names(k)))
      end do
      call get_stable_mass_frac(cids, size(names), abun_in, out)
      if (cid == 'zero_sum' .or. cid == 'mix_multi') then
         do k = 1, solsiz
            if (out(k) /= 0.0_dp) then
               call write_fp_row(iu, 'stable_decay', cid, trim(namsol(k)), '', k, '', out(k))
            end if
         end do
      else
         do k = 1, solsiz
            if (out(k) /= 0.0_dp .or. k == 2 .or. k == 4) then
               call write_fp_row(iu, 'stable_decay', cid, trim(namsol(k)), '', k, '', out(k))
            end if
         end do
      end if
   end subroutine emit_decay_case

   subroutine emit_energetics_rows(iu)
      integer, intent(in) :: iu
      integer :: ih1_l, ihe3_l, ihe4_l, ic12_l, in14_l, io16_l
      integer :: r_pp(5), r_3a(4), r_co(3), r_empty(0)
      real(dp), allocatable :: y_vec(:)
      real(dp) :: bval, qt

      ih1_l = get_nuclide_index('h1')
      ihe3_l = get_nuclide_index('he3')
      ihe4_l = get_nuclide_index('he4')
      ic12_l = get_nuclide_index('c12')
      in14_l = get_nuclide_index('n14')
      io16_l = get_nuclide_index('o16')

      call write_fp_row(iu, 'energetics', 'mass_excess_o16', 'o16', '', io16_l, '', get_mass_excess(chem_isos, io16_l))
      call write_fp_row(iu, 'energetics', 'get_Q_o16', 'o16', '', io16_l, '', get_Q(chem_isos, io16_l))
      call write_fp_row(iu, 'energetics', 'get_Q_c12', 'c12', '', ic12_l, '', get_Q(chem_isos, ic12_l))

      r_pp = [ihe3_l, ihe3_l, ihe4_l, ih1_l, ih1_l]
      qt = reaction_Qtotal(2, 3, r_pp, chem_isos)
      call write_fp_row(iu, 'energetics', 'qtotal_he3_he3', '', '', 5, '', qt)

      r_3a = [ihe4_l, ihe4_l, ihe4_l, ic12_l]
      qt = reaction_Qtotal(3, 1, r_3a, chem_isos)
      call write_fp_row(iu, 'energetics', 'qtotal_3alpha', '', '', 4, '', qt)

      r_co = [ic12_l, ihe4_l, io16_l]
      qt = reaction_Qtotal(2, 1, r_co, chem_isos)
      call write_fp_row(iu, 'energetics', 'qtotal_c12_ag', '', '', 3, '', qt)

      qt = reaction_Qtotal(0, 0, r_empty, chem_isos)
      call write_fp_row(iu, 'energetics', 'qtotal_empty', '', '', 0, '', qt)

      allocate(y_vec(num_chem_isos))
      y_vec = 0.0_dp
      y_vec(ic12_l) = 0.25_dp
      y_vec(io16_l) = 0.75_dp
      bval = binding_energy(chem_isos, y_vec)
      call write_fp_row(iu, 'energetics', 'binding_energy_c12_o16', '', '', 0, '', bval)
      y_vec(in14_l) = -0.1_dp
      bval = binding_energy(chem_isos, y_vec)
      call write_fp_row(iu, 'energetics', 'binding_energy_neg', '', '', 0, '', bval)
      y_vec(in14_l) = qnan
      bval = binding_energy(chem_isos, y_vec)
      call write_fp_row(iu, 'energetics', 'binding_energy_nan', '', '', 0, '', bval)
      deallocate(y_vec)
   end subroutine emit_energetics_rows

   subroutine emit_composition_rows(iu)
      integer, intent(in) :: iu
      integer :: cids2(2), cids8(8), cids1(1), empty_ids(0)
      real(dp) :: x2(2), x8(8), x1(1), empty_x(0)

      cids2 = [get_nuclide_index('c12'), get_nuclide_index('fe56')]
      x2 = [0.5_dp, 0.5_dp]
      call emit_comp_case(iu, 'c12_fe56_50_50', cids2, x2, .false.)
      call emit_comp_case(iu, 'c12_fe56_basic', cids2, x2, .true.)

      cids8 = [ &
         get_nuclide_index('h1'), get_nuclide_index('he3'), get_nuclide_index('he4'), &
         get_nuclide_index('c12'), get_nuclide_index('n14'), get_nuclide_index('o16'), &
         get_nuclide_index('ne20'), get_nuclide_index('fe56')]
      x8 = [0.68_dp, 3.0e-5_dp, 0.28_dp, 0.008_dp, 0.003_dp, 0.02_dp, 0.005_dp, 0.00397_dp]
      call emit_comp_case(iu, 'mix8_stellar', cids8, x8, .false.)

      cids1 = [get_nuclide_index('c10')]; x1 = [1.0_dp]
      call emit_comp_case(iu, 'single_c10', cids1, x1, .true.)
      cids1 = [get_nuclide_index('n11')]; x1 = [1.0_dp]
      call emit_comp_case(iu, 'single_n11', cids1, x1, .true.)

      ! Edge cases: num_isos = 0, raw_xz < 0, raw_xz > 1, raw_xz = -0.0, NaN in h1 vs c12, trailing excess x
      call emit_comp_case(iu, 'empty_num_isos_0', empty_ids, empty_x, .true.)

      cids2 = [get_nuclide_index('h1'), get_nuclide_index('he4')]
      x2 = [0.7_dp, 0.5_dp]
      call emit_comp_case(iu, 'raw_xz_neg', cids2, x2, .true.)
      x2 = [-0.1_dp, 0.0_dp]
      call emit_comp_case(iu, 'raw_xz_gt_one', cids2, x2, .true.)
      x2 = [1.0_dp, nzero]
      call emit_comp_case(iu, 'raw_xz_nzero', cids2, x2, .true.)
      x2 = [qnan, 0.25_dp]
      call emit_comp_case(iu, 'nan_in_h1', cids2, x2, .true.)
      x2 = [pinf, 0.25_dp]
      call emit_comp_case(iu, 'pinf_in_h1', cids2, x2, .true.)
      x2 = [ninf, 0.25_dp]
      call emit_comp_case(iu, 'ninf_in_h1', cids2, x2, .true.)
      cids2 = [get_nuclide_index('h1'), get_nuclide_index('c12')]
      x2 = [0.7_dp, qnan]
      call emit_comp_case(iu, 'nan_in_c12', cids2, x2, .true.)
   end subroutine emit_composition_rows

   subroutine emit_comp_case(iu, cid, chem_ids, x, skip_p)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: cid
      integer, intent(in) :: chem_ids(:)
      real(dp), intent(in) :: x(:)
      logical, intent(in) :: skip_p

      integer :: n, k
      real(dp) :: xh, xhe, xz, abar, zbar, z2bar, z53bar, ye, mc, sumx
      real(dp) :: da(size(chem_ids)), dz(size(chem_ids)), dmc(size(chem_ids))
      character(len=24) :: plbl

      n = size(chem_ids)
      if (skip_p) then
         call basic_composition_info(n, chem_ids, x, xh, xhe, xz, abar, zbar, z2bar, z53bar, ye, mc, sumx)
      else
         call composition_info(n, chem_ids, x, xh, xhe, xz, abar, zbar, z2bar, z53bar, ye, mc, sumx, da, dz, dmc)
      end if

      call write_fp_row(iu, 'composition', cid, 'xh', '', n, '', xh)
      call write_fp_row(iu, 'composition', cid, 'xhe', '', n, '', xhe)
      call write_fp_row(iu, 'composition', cid, 'xz', '', n, '', xz)
      call write_fp_row(iu, 'composition', cid, 'abar', '', n, '', abar)
      call write_fp_row(iu, 'composition', cid, 'zbar', '', n, '', zbar)
      call write_fp_row(iu, 'composition', cid, 'z2bar', '', n, '', z2bar)
      call write_fp_row(iu, 'composition', cid, 'z53bar', '', n, '', z53bar)
      call write_fp_row(iu, 'composition', cid, 'ye', '', n, '', ye)
      call write_fp_row(iu, 'composition', cid, 'mass_correction', '', n, '', mc)
      call write_fp_row(iu, 'composition', cid, 'sumx', '', n, '', sumx)
      if (.not. skip_p) then
         do k = 1, n
            write(plbl, '("dabar_dx_",I0)') k
            call write_fp_row(iu, 'composition', cid, trim(plbl), '', k, '', da(k))
            write(plbl, '("dzbar_dx_",I0)') k
            call write_fp_row(iu, 'composition', cid, trim(plbl), '', k, '', dz(k))
            write(plbl, '("dmc_dx_",I0)') k
            call write_fp_row(iu, 'composition', cid, trim(plbl), '', k, '', dmc(k))
         end do
      end if
   end subroutine emit_comp_case

   subroutine emit_custom_isotopes_io_rows(iu, scratch, orig_dir)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: scratch, orig_dir
      integer :: ios_val, iunit_w, id1, id2

      ! Redirect mesa_data_dir cleanly to local build scratch dir (never touches $MESA_DIR)
      mesa_data_dir = trim(scratch)

      ! Case A: valid with NaN, extra token (>6), reordered neut/h1, trailing blanks, upper/mixed case name
      open(newunit=iunit_w, file=trim(scratch)//'/chem_data/custom_a.data', status='replace', action='write')
      write(iunit_w, '(A)') 'header skipped (any col count)'
      write(iunit_w, '(A)') 'd2  2.0141018  1  1  1.0  13.0  EXTRA_IGNORED'
      write(iunit_w, '(A)') ' 1.0  2.0  3.0  4.0  5.0  6.0  7.0  8.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') 'h1  NaN  1  0  Inf  7.5'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') 'neut  1.0086649  0  1  0.5  8.5'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ''
      write(iunit_w, '(A)') '   '
      close(iunit_w)

      call chem_shutdown()
      ios_val = 0
      call do_read_chem_isos('custom_a.data', ios_val)
      chem_has_been_initialized = .true.
      call write_int_row(iu, 'custom_io', 'custom_a_ierr', '', '', ios_val, '')
      if (ios_val == 0) then
         call write_int_row(iu, 'custom_io', 'custom_a_n', '', '', num_chem_isos, '')
         call write_fp_row(iu, 'custom_io', 'custom_a_del_Mp', '', '', 0, '', del_Mp)
         call write_fp_row(iu, 'custom_io', 'custom_a_del_Mn', '', '', 0, '', del_Mn)
         id1 = get_nuclide_index('d2')
         id2 = get_nuclide_index('h1')
         call write_fp_row(iu, 'custom_io', 'custom_a_d2_be', '', '', id1, '', chem_isos% binding_energy(id1))
         call write_fp_row(iu, 'custom_io', 'custom_a_h1_spin', '', '', id2, '', chem_isos% spin(id2))
         call write_fp_row(iu, 'custom_io', 'custom_a_d2_pf2', '', '', id1, '', chem_isos% pfcn(2, id1))
      end if

      ! Case B: mid-body blank line between nuclides
      open(newunit=iunit_w, file=trim(scratch)//'/chem_data/custom_mid_blank.data', status='replace', action='write')
      write(iunit_w, '(A)') 'header'
      write(iunit_w, '(A)') 'h1  1.007825  1  0  0.5  7.28897'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ''
      write(iunit_w, '(A)') 'neut  1.008665  0  1  0.5  8.0713'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      close(iunit_w)

      call free_nuclide_data(chem_isos)
      if (associated(chem_isos_dict)) call integer_dict_free(chem_isos_dict)
      ios_val = 0
      call do_read_chem_isos('custom_mid_blank.data', ios_val)
      call write_int_row(iu, 'custom_io', 'custom_mid_blank_ierr', '', '', ios_val, '')

      ! Case C: non-contiguous (Z, N) isomers to verify exit iso_loop behavior
      open(newunit=iunit_w, file=trim(scratch)//'/chem_data/custom_noncontig.data', status='replace', action='write')
      write(iunit_w, '(A)') 'header'
      write(iunit_w, '(A)') 'al26-1  26.0  13  13  5.0  -12.2'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') 'h1  1.007825  1  0  0.5  7.28897'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') 'al26-2  26.0  13  13  0.0  -12.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      write(iunit_w, '(A)') ' 1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0'
      close(iunit_w)

      call free_nuclide_data(chem_isos)
      if (associated(chem_isos_dict)) call integer_dict_free(chem_isos_dict)
      ios_val = 0
      call do_read_chem_isos('custom_noncontig.data', ios_val)
      chem_has_been_initialized = .true.
      call write_int_row(iu, 'custom_io', 'noncontig_ierr', '', '', ios_val, '')
      call write_int_row(iu, 'custom_io', 'noncontig_iso1', '13,13', '1', lookup_ZN_isomeric_state(13, 13, 1), '')
      call write_int_row(iu, 'custom_io', 'noncontig_iso2', '13,13', '2', lookup_ZN_isomeric_state(13, 13, 2), '')
      call free_nuclide_data(chem_isos)
      if (associated(chem_isos_dict)) call integer_dict_free(chem_isos_dict)
      chem_has_been_initialized = .false.

      mesa_data_dir = orig_dir
   end subroutine emit_custom_isotopes_io_rows

end program gen_chem_oracles
