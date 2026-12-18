! SPDX-License-Identifier: GPL-3.0-or-later
!
! Program : gen_gyre_site_oracles
! Purpose : exact IEEE-754 rows for the MAX/MIN call sites of the MESA 26.4.1
!           GYRE build that are reached only through a model: Delta_g
!           (evol_model_m), the UPPER_DELTA and LOWER_DELTA frequency scales
!           (freq_context_m), the dx_snap floor of init_mesa_model
!           (mesa_file_m), the deps FILE clamp of context_t (context_m), and
!           the restrict_roots MINVAL/MAXVAL of get_modes (gyre_mesa_m).
!           NaN values are injected so the two operand orders give different
!           results (#1455).
!
! Usage:
!   gen_gyre_site_oracles <out.tsv>
!
! Inputs: ../gyre_r2_oracles/fixtures/{ms.gyre,ms.in,wolf_deps.dat} and the
! files in fixtures/ of this directory.

module gen_gyre_site_oracles_m

   use const_def, only: dp, standard_cgrav, clight, crad, Msun, Rsun, Lsun
   use gyre_mesa_m
   use gyre_m, only: model_t, evol_model_t, point_t, grid_t, model_par_t, &
      mode_par_t, osc_par_t, rot_par_t, num_par_t, grid_par_t, scan_par_t, &
      context_t, state_rt, state_ct, read_model_par, init_mesa_model
   use freq_context_m, only: freq_scale_cx => freq_scale
   use math_m, only: init_math
   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, save :: out_unit = -1
   character(:), allocatable, save :: line
   integer, save :: scan_id = 0
   integer, save :: mode_count = 0
   logical, save :: xref_rows = .FALSE.

   character(*), parameter :: R2 = '../gyre_r2_oracles/fixtures/'

contains

   function hx(x) result(h)
      real(dp), intent(in) :: x
      character(16)        :: h
      write(h, '(Z16.16)') TRANSFER(x, 0_INT64)
   end function hx

   function mkreal(bits) result(x)
      integer(INT64), intent(in) :: bits
      real(dp)                   :: x
      x = TRANSFER(bits, 0._dp)
   end function mkreal

   subroutine start(tag, id)
      character(*), intent(in) :: tag
      integer, intent(in)      :: id
      character(24) :: buf
      write(buf, '(I0)') id
      line = TRIM(tag) // CHAR(9) // TRIM(buf)
   end subroutine start

   subroutine add_i(i)
      integer, intent(in) :: i
      character(24) :: buf
      write(buf, '(I0)') i
      line = line // CHAR(9) // TRIM(buf)
   end subroutine add_i

   subroutine add_r(x)
      real(dp), intent(in) :: x
      line = line // CHAR(9) // hx(x)
   end subroutine add_r

   subroutine add_c(z)
      complex(dp), intent(in) :: z
      line = line // CHAR(9) // hx(REAL(z, dp)) // ' ' // hx(AIMAG(z))
   end subroutine add_c

   subroutine emit()
      write(out_unit, '(A)') line
   end subroutine emit

   subroutine set_mesa_constants(mesa_dir)
      character(*), intent(in) :: mesa_dir
      call init_math()
      call set_constant('G_GRAVITY', standard_cgrav)
      call set_constant('C_LIGHT', clight)
      call set_constant('A_RADIATION', crad)
      call set_constant('M_SUN', Msun)
      call set_constant('R_SUN', Rsun)
      call set_constant('L_SUN', Lsun)
      call set_constant('GYRE_DIR', TRIM(mesa_dir)//'/gyre/gyre')
   end subroutine set_mesa_constants

   subroutine load_model(file, global_data, point_data, version)

      character(*), intent(in)           :: file
      real(dp), allocatable, intent(out) :: global_data(:)
      real(dp), allocatable, intent(out) :: point_data(:,:)
      integer, intent(out)               :: version

      integer :: unit, n, k, k_chk

      open(NEWUNIT=unit, FILE=file, STATUS='OLD', ACTION='READ')
      allocate(global_data(3))
      read(unit, *) n, global_data, version
      if (version /= 101) stop 'gen_gyre_site_oracles: expected version 101'
      allocate(point_data(18, n))
      do k = 1, n
         read(unit, *) k_chk, point_data(:, k)
         if (k_chk /= k) stop 'gen_gyre_site_oracles: index mismatch'
      end do
      close(unit)

   end subroutine load_model

   ! The special values used below
   function special(i) result(x)
      integer, intent(in) :: i
      real(dp)            :: x
      select case (i)
      case (1)
         x = mkreal(INT(Z'7FF8000000000000', INT64))
      case (2)
         x = mkreal(INT(Z'FFF8000000000000', INT64))
      case (3)
         x = mkreal(INT(Z'7FF0000000000000', INT64))
      case (4)
         x = mkreal(INT(Z'FFF0000000000000', INT64))
      case (5)
         x = mkreal(INT(Z'8000000000000000', INT64))
      case default
         x = 0._dp
      end select
   end function special

   ! DELTA and FREQ_SCALE rows. Injection codes: 0 none, 1 NaN N2 at
   ! point 40 (As is NaN there, so MAX(As/c_1, 0) decides Delta_g), 2 NaN
   ! Gamma_1 at point 40 (Delta_p is NaN, Delta_g is finite, so the MAX and
   ! MIN of UPPER_DELTA and LOWER_DELTA decide), 3 both.
   subroutine delta_rows(global0, point0, version, md_p, os_p, rt_p, ml_p)

      real(dp), intent(in)          :: global0(:)
      real(dp), intent(in)          :: point0(:,:)
      integer, intent(in)           :: version
      type(mode_par_t), intent(in)  :: md_p
      type(osc_par_t), intent(in)   :: os_p
      type(rot_par_t), intent(in)   :: rt_p
      type(model_par_t), intent(in) :: ml_p

      real(dp), allocatable       :: point_data(:,:)
      type(evol_model_t), pointer :: em => null()
      class(model_t), pointer     :: ml => null()
      type(grid_t)                :: gr
      type(context_t)             :: cx
      integer                     :: inj, n
      real(dp)                    :: xa, xb

      do inj = 0, 3

         point_data = point0
         if (inj == 1 .OR. inj == 3) point_data(8, 40) = special(1)
         if (inj == 2 .OR. inj == 3) point_data(9, 40) = special(1)

         call init_mesa_model(ml_p, global0, point_data, version, em)
         ml => em
         gr = em%grid()
         n = gr%n

         call start('DELTA', inj)
         xa = gr%pt(1)%x
         xb = gr%pt(n)%x
         call add_r(em%Delta_p(xa, xb))
         call add_r(em%Delta_g(xa, xb, 2._dp))
         call add_r(em%Delta_g(xa, xb, 6._dp))
         xa = gr%pt(30)%x
         xb = gr%pt(50)%x
         call add_r(em%Delta_p(xa, xb))
         call add_r(em%Delta_g(xa, xb, 2._dp))
         call emit()

         cx = context_t(ml, gr, md_p, os_p, rt_p)
         call start('FREQ_SCALE', inj)
         call add_r(freq_scale_cx('ACOUSTIC_DELTA', cx, md_p, os_p))
         call add_r(freq_scale_cx('GRAVITY_DELTA', cx, md_p, os_p))
         call add_r(freq_scale_cx('UPPER_DELTA', cx, md_p, os_p))
         call add_r(freq_scale_cx('LOWER_DELTA', cx, md_p, os_p))
         call emit()

         nullify(ml)
         deallocate(em)

      end do

   end subroutine delta_rows

   ! SNAP rows: init_mesa_model snaps with MAX(dx_snap, EPSILON). The first
   ! point is moved to x = 1E-17 and the third point to within 1E-18 of the
   ! second, so a NaN dx_snap snaps both with one operand order and neither
   ! with the other.
   subroutine snap_rows(global0, point0, version, ml_p0)

      real(dp), intent(in)          :: global0(:)
      real(dp), intent(in)          :: point0(:,:)
      integer, intent(in)           :: version
      type(model_par_t), intent(in) :: ml_p0

      real(dp), allocatable       :: point_data(:,:)
      type(evol_model_t), pointer :: em => null()
      type(model_par_t)           :: ml_p
      type(grid_t)                :: gr
      real(dp)                    :: dx(7)
      integer                     :: i, j

      dx = [special(1), special(2), special(5), 0._dp, -1._dp, 1.E-20_dp, 1.E-12_dp]

      point_data = point0
      point_data(1, 1) = 1.E-17_dp*global0(2)
      point_data(1, 3) = point_data(1, 2)*(1._dp + 4._dp*EPSILON(1._dp))

      do i = 1, SIZE(dx)
         ml_p = ml_p0
         ml_p%dx_snap = dx(i)
         call init_mesa_model(ml_p, global0, point_data, version, em)
         gr = em%grid()
         call start('SNAP', i)
         call add_r(dx(i))
         call add_i(gr%n)
         do j = 1, 4
            call add_i(gr%pt(j)%s)
            call add_r(gr%pt(j)%x)
         end do
         call add_r(em%Delta_p(gr%pt(1)%x, gr%pt(gr%n)%x))
         call emit()
         deallocate(em)
      end do

   end subroutine snap_rows

   ! EPS_FILE rows: eps_rho and eps_T of a context built with
   ! deps_source = 'FILE' clamp omega with MIN(MAX(omega, omega_min),
   ! omega_max).
   subroutine eps_rows(global0, point0, version, md_p, os_p0, rt_p, ml_p)

      real(dp), intent(in)          :: global0(:)
      real(dp), intent(in)          :: point0(:,:)
      integer, intent(in)           :: version
      type(mode_par_t), intent(in)  :: md_p
      type(osc_par_t), intent(in)   :: os_p0
      type(rot_par_t), intent(in)   :: rt_p
      type(model_par_t), intent(in) :: ml_p

      type(evol_model_t), pointer :: em => null()
      class(model_t), pointer     :: ml => null()
      type(osc_par_t)             :: os_p
      type(grid_t)                :: gr
      type(context_t)             :: cx
      type(state_rt)              :: st_r
      type(state_ct)              :: st_c
      real(dp)                    :: om(12)
      complex(dp)                 :: zr, zt
      real(dp)                    :: rr, rt
      integer                     :: i

      om = [special(1), special(2), special(3), special(4), special(5), 0._dp, &
         1.E-300_dp, 0.1_dp, 1._dp, 3._dp, 30._dp, 1.E300_dp]

      os_p = os_p0
      os_p%deps_source = 'FILE'
      os_p%deps_file = R2 // 'wolf_deps.dat'
      os_p%deps_file_format = 'WOLF'

      call init_mesa_model(ml_p, global0, point0, version, em)
      ml => em
      gr = em%grid()
      cx = context_t(ml, gr, md_p, os_p, rt_p)

      do i = 1, SIZE(om)
         st_r = state_rt(om(i))
         st_c = state_ct(CMPLX(om(i), 0.5_dp, dp), om(i))
         rr = cx%eps_rho(st_r, gr%pt(1))
         rt = cx%eps_T(st_r, gr%pt(1))
         zr = cx%eps_rho(st_c, gr%pt(1))
         zt = cx%eps_T(st_c, gr%pt(1))
         call start('EPS_FILE', i)
         call add_r(om(i))
         call add_r(rr)
         call add_r(rt)
         call add_c(zr)
         call add_c(zt)
         call emit()
      end do

      nullify(ml)
      deallocate(em)

   end subroutine eps_rows

   subroutine user_sub(md, ipar, rpar, retcode)
      type(mode_t), intent(in) :: md
      integer, intent(inout)   :: ipar(:)
      real(dp), intent(inout)  :: rpar(:)
      integer, intent(out)     :: retcode
      mode_count = mode_count + 1
      if (xref_rows) then
         ! j_ref = MINLOC(ABS(x - MIN(MAX(x_ref, pt_i%x), pt_o%x))):
         ! a NaN x_ref gives j_ref = 1 in the object order (wave_m.o
         ! +0xc00b, +0xc01b) and j_ref = n in the reversed order
         call start('XREF_MODE', scan_id)
         call add_i(mode_count)
         call add_i(md%n_pg)
         call add_i(md%j_ref)
         call add_c(md%omega)
      else
         call start('RESTRICT_MODE', scan_id)
         call add_i(mode_count)
         call add_i(md%n_pg)
         call add_c(md%omega)
      end if
      call emit()
      retcode = 0
   end subroutine user_sub

end module gen_gyre_site_oracles_m

program gen_gyre_site_oracles

   use gen_gyre_site_oracles_m

   implicit none

   character(4096)                 :: out_file, mesa_dir
   character(256)                  :: sdk_ver
   real(dp), allocatable           :: global_data(:)
   real(dp), allocatable           :: point_data(:,:)
   integer                         :: version, i
   integer                         :: ipar(1)
   real(dp)                        :: rpar(1)
   type(model_par_t)               :: ml_p
   type(mode_par_t), allocatable   :: md_p(:)
   type(osc_par_t), allocatable    :: os_p(:)
   type(rot_par_t), allocatable    :: rt_p(:)
   type(scan_par_t), allocatable   :: sc_p(:)
   character(16), parameter        :: SCANS(2) = [character(16) :: &
      'scan_plain.txt', 'scan_part.txt']
   integer(INT64), parameter       :: XREFS(6) = [ &
      INT(Z'7FF8000000000000', INT64), INT(Z'FFF8000000000000', INT64), &
      INT(Z'8000000000000000', INT64), INT(Z'0000000000000000', INT64), &
      INT(Z'3FE0000000000000', INT64), INT(Z'3FF0000000000000', INT64)]

   if (COMMAND_ARGUMENT_COUNT() /= 1) stop 'usage: gen_gyre_site_oracles out.tsv'
   call GET_COMMAND_ARGUMENT(1, out_file)
   call GET_ENVIRONMENT_VARIABLE('MESA_DIR', mesa_dir)
   call GET_ENVIRONMENT_VARIABLE('MESASDK_VERSION_STR', sdk_ver)
   if (LEN_TRIM(sdk_ver) == 0) sdk_ver = 'unknown'

   open(NEWUNIT=out_unit, FILE=TRIM(out_file), STATUS='REPLACE', ACTION='WRITE')
   write(out_unit, '(A)') '# SPYRES GYRE MAX/MIN call-site rows (#1455)'
   write(out_unit, '(A)') '# mesa_version: r26.4.1'
   write(out_unit, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(out_unit, '(A)') '# mesa_zenodo_record: 19722306'
   write(out_unit, '(A)') '# gyre_version: 8.1 (bundled with MESA 26.4.1)'
   write(out_unit, '(A)') '# mesasdk_version: ' // TRIM(sdk_ver)
   write(out_unit, '(A)') '# compiler: ' // 'gfortran (MESA SDK)'
   write(out_unit, '(A)') '# driver: benchmarks/fortran_mesa/gyre_site_oracles/gen_gyre_site_oracles.f90'
   write(out_unit, '(A)') '# format: tab-separated records; reals as Z16.16 IEEE-754 binary64 hex,'
   write(out_unit, '(A)') '#         complex as "re im"'

   call load_model(R2 // 'ms.gyre', global_data, point_data, version)

   call init(R2 // 'ms.in')
   call set_mesa_constants(TRIM(mesa_dir))
   call get_par(model_par=ml_p, mode_par=md_p, osc_par=os_p, rot_par=rt_p)
   md_p(1)%l = 1

   call delta_rows(global_data, point_data, version, md_p(1), os_p(1), rt_p(1), ml_p)
   call snap_rows(global_data, point_data, version, ml_p)
   call eps_rows(global_data, point_data, version, md_p(1), os_p(1), rt_p(1), ml_p)

   call final()

   ! restrict_roots: an adiabatic bracket search on frequency scans read
   ! from files. The operand order of the MINVAL/MAXVAL (gyre_mesa_m.fypp:
   ! 324-331) is not observable: the reductions skip NaN, and the scan is
   ! sorted and made unique first (unique_indices keeps one of +0 and -0,
   ! since -0 /= +0 is false), so either order gives the same extremes. A
   ! NaN or zero first omega_c also stops check_scan (scan_m.fypp:313).
   ! These rows record the restricted search on NaN-free scans.
   call init('fixtures/restrict.in')
   call set_mesa_constants(TRIM(mesa_dir))
   call set_model(global_data, point_data, version)
   do i = 1, SIZE(SCANS)
      call get_par(scan_par=sc_p)
      sc_p(1)%file = 'fixtures/' // TRIM(SCANS(i))
      call set_par(scan_par=sc_p)
      scan_id = i
      mode_count = 0
      call get_modes(0, user_sub, ipar, rpar)
      call start('RESTRICT_END', scan_id)
      call add_i(mode_count)
      call emit()
   end do

   ! XREF: MIN(MAX(os_p%x_ref, pt_i%x), pt_o%x) of wave_t (wave_m.fypp:226)
   ! with NaN, signed-zero and interior x_ref, on the plain scan.
   ! get_par and set_par copy osc_par only when model_par is present
   ! (gyre_mesa_m.fypp:152 and 186, #1359), so model_par is passed too.
   call get_par(model_par=ml_p, osc_par=os_p, scan_par=sc_p)
   sc_p(1)%file = 'fixtures/' // TRIM(SCANS(1))
   xref_rows = .TRUE.
   do i = 1, SIZE(XREFS)
      os_p(1)%x_ref = mkreal(XREFS(i))
      call set_par(model_par=ml_p, osc_par=os_p, scan_par=sc_p)
      scan_id = i
      mode_count = 0
      call get_modes(0, user_sub, ipar, rpar)
      call start('XREF_END', scan_id)
      call add_r(os_p(1)%x_ref)
      call add_i(mode_count)
      call emit()
   end do
   call final()

   close(out_unit)

end program gen_gyre_site_oracles
