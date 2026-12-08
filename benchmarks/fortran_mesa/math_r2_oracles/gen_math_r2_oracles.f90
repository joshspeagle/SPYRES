! SPDX-License-Identifier: GPL-3.0-or-later
! Wide bit-exact IEEE-754 oracle generator for MESA 26.4.1 `math` (`CRMATH`)
! and `libgcc` `binary128` (`real(qp)`) NaN/arithmetic rules (#1541, #1555).

program gen_math_r2_oracles
   use const_def, only: dp, qp
   use math_def, only: max_precomp_ints, pre_z
   use math_lib
   use iso_fortran_env, only: int32, int64
   implicit none

   character(len=512) :: out_path, sdk_ver
   integer :: u, ios, i, j
   integer(int64) :: seed1, seed2
   integer(int64) :: edges(27), exp10_extra(22)
   integer(int64) :: powr_bases(16), powr_exps(18)
   integer(int64) :: powi_bases(18)
   integer :: powi_exps(16)
   real(dp) :: x, y, r

   out_path = "mesa_26_4_1_math_r2_oracles.tsv"
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   end if

   sdk_ver = "unknown"
   call get_environment_variable("MESASDK_VERSION_STR", sdk_ver, status=ios)
   if (ios /= 0 .or. len_trim(sdk_ver) == 0) sdk_ver = "unknown"

   call math_init()

   open(newunit=u, file=trim(out_path), status="replace", action="write", &
      iostat=ios)
   if (ios /= 0) stop "failed to open output TSV"

   write(u, '(A)') "# MESA 26.4.1 math R2 bit-exact oracle vectors"
   write(u, '(A)') "# mesa_version: r26.4.1"
   write(u, '(A)') "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd"
   write(u, '(A,A)') "# sdk_version: ", trim(sdk_ver)
   write(u, '(A)') "# math_backend: CRMATH"
   write(u, '(A)') "# columns: TAG<TAB>payload..."

   edges = [ &
      int(Z'0000000000000000', int64), &
      int(Z'8000000000000000', int64), &
      int(Z'0000000000000001', int64), &
      int(Z'8000000000000001', int64), &
      int(Z'000FFFFFFFFFFFFF', int64), &
      int(Z'800FFFFFFFFFFFFF', int64), &
      int(Z'0010000000000000', int64), &
      int(Z'8010000000000000', int64), &
      int(Z'2B50CC9772470298', int64), &
      int(Z'2B617F7D4ED8C33E', int64), &
      int(Z'2B6A3F3BF64524DD', int64), &
      int(Z'BFF0000000000000', int64), &
      int(Z'BFE75C28F5C28F5C', int64), &
      int(Z'3FD0000000000000', int64), &
      int(Z'3FE0000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'3FF3C0CA428C59FB', int64), &
      int(Z'4000000000000000', int64), &
      int(Z'4024000000000000', int64), &
      int(Z'4059000000000000', int64), &
      int(Z'7FEFFFFFFFFFFFFF', int64), &
      int(Z'FFEFFFFFFFFFFFFF', int64), &
      int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'FFF8000000000005', int64), &
      int(Z'7FF0000000000001', int64) ]

   do i = 1, size(edges)
      x = transfer(edges(i), x)
      call emit_u(u, "SAFE_SQRT", edges(i), safe_sqrt(x))
      call emit_u(u, "SAFE_LOG", edges(i), safe_log(x))
      call emit_u(u, "SAFE_LOG10", edges(i), safe_log10(x))
      call emit_u(u, "EXP10", edges(i), exp10(x))
      call emit_u(u, "POWM1", edges(i), powm1(x))
      call emit_u(u, "POW2", edges(i), pow2(x))
      call emit_u(u, "POW3", edges(i), pow3(x))
      call emit_u(u, "POW4", edges(i), pow4(x))
      call emit_u(u, "POW5", edges(i), pow5(x))
      call emit_u(u, "POW6", edges(i), pow6(x))
      call emit_u(u, "POW7", edges(i), pow7(x))
      call emit_u(u, "POW8", edges(i), pow8(x))
   end do

   exp10_extra = [ &
      transfer(-500.0_dp, 0_int64), transfer(-400.0_dp, 0_int64), &
      transfer(-325.0_dp, 0_int64), transfer(-324.0_dp, 0_int64), &
      transfer(-323.0_dp, 0_int64), transfer(-309.0_dp, 0_int64), &
      transfer(-308.0_dp, 0_int64), transfer(-100.0_dp, 0_int64), &
      transfer(-2.0_dp, 0_int64),   transfer(-1.0_dp, 0_int64), &
      transfer(-0.5_dp, 0_int64),   transfer(0.5_dp, 0_int64), &
      transfer(1.5_dp, 0_int64),    transfer(3.0_dp, 0_int64), &
      transfer(12.345_dp, 0_int64), transfer(-12.345_dp, 0_int64), &
      transfer(308.0_dp, 0_int64),  transfer(309.0_dp, 0_int64), &
      transfer(400.0_dp, 0_int64),  transfer(500.0_dp, 0_int64), &
      transfer(2147483648.0_dp, 0_int64), transfer(-2147483648.0_dp, 0_int64) ]
   do i = 1, size(exp10_extra)
      x = transfer(exp10_extra(i), x)
      call emit_u(u, "EXP10", exp10_extra(i), exp10(x))
   end do

   powr_bases = [ &
      int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
      int(Z'0000000000000001', int64), int(Z'8010000000000000', int64), &
      transfer(0.5_dp, 0_int64),       transfer(1.0_dp, 0_int64), &
      transfer(-1.0_dp, 0_int64),      transfer(2.0_dp, 0_int64), &
      transfer(-2.0_dp, 0_int64),      transfer(10.0_dp, 0_int64), &
      int(Z'7FEFFFFFFFFFFFFF', int64), int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), int(Z'7FF8000000000000', int64), &
      int(Z'FFF8000000000005', int64), int(Z'7FF0000000000001', int64) ]
   powr_exps = [ &
      int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
      transfer(0.5_dp, 0_int64),       transfer(-1.0_dp, 0_int64), &
      transfer(2.0_dp, 0_int64),       transfer(3.0_dp, 0_int64), &
      transfer(-3.0_dp, 0_int64),      transfer(99.0_dp, 0_int64), &
      transfer(-99.0_dp, 0_int64),     transfer(100.0_dp, 0_int64), &
      transfer(-100.0_dp, 0_int64),    transfer(2.5_dp, 0_int64), &
      transfer(-2.5_dp, 0_int64),      int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), int(Z'7FF8000000000000', int64), &
      int(Z'FFF8000000000005', int64), int(Z'7FF0000000000001', int64) ]
   do i = 1, size(powr_bases)
      x = transfer(powr_bases(i), x)
      do j = 1, size(powr_exps)
         y = transfer(powr_exps(j), y)
         r = pow(x, y)
         write(u, '(A,A,Z16.16,A,Z16.16,A,Z16.16)') "POW_R", achar(9), &
            powr_bases(i), achar(9), powr_exps(j), achar(9), &
            transfer(r, 0_int64)
      end do
   end do

   powi_bases = [ &
      int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
      int(Z'0000000000000001', int64), int(Z'8000000000000001', int64), &
      transfer(0.5_dp, 0_int64),       transfer(1.0_dp, 0_int64), &
      transfer(-1.0_dp, 0_int64),      transfer(2.0_dp, 0_int64), &
      transfer(-2.0_dp, 0_int64),      transfer(1.0001_dp, 0_int64), &
      transfer(-1.0001_dp, 0_int64),   int(Z'7FEFFFFFFFFFFFFF', int64), &
      int(Z'FFEFFFFFFFFFFFFF', int64), int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), int(Z'7FF8000000000000', int64), &
      int(Z'FFF8000000000005', int64), int(Z'7FF0000000000001', int64) ]
   powi_exps = [ 0, 1, -1, 2, -2, 3, -3, 99, -99, 100, -100, 1024, -1024, &
      3000, -3000, 5000 ]
   do i = 1, size(powi_bases)
      x = transfer(powi_bases(i), x)
      do j = 1, size(powi_exps)
         r = pow(x, powi_exps(j))
         write(u, '(A,A,Z16.16,A,I0,A,Z16.16)') "POW_I", achar(9), &
            powi_bases(i), achar(9), powi_exps(j), achar(9), &
            transfer(r, 0_int64)
      end do
   end do

   call emit_pre_z_table(u)
   seed1 = 123456789_int64
   seed2 = 987654321_int64
   call emit_math_io_sections(u, edges, seed1, seed2)
   call emit_quad_sections(u)

   close(u)

contains

   subroutine emit_u(unit, tag, bx, val)
      integer, intent(in) :: unit
      character(len=*), intent(in) :: tag
      integer(int64), intent(in) :: bx
      real(dp), intent(in) :: val
      write(unit, '(A,A,Z16.16,A,Z16.16)') trim(tag), achar(9), bx, &
         achar(9), transfer(val, 0_int64)
   end subroutine emit_u

   subroutine emit_pre_z_table(unit)
      integer, intent(in) :: unit
      integer :: z
      character(len=1) :: t
      t = achar(9)
      do z = 1, max_precomp_ints
         write(unit, '(A,A,I0,33(A,Z16.16))') "PRE_Z", t, z, &
            t, transfer(pre_z(z)%z2, 0_int64), &
            t, transfer(pre_z(z)%z3, 0_int64), &
            t, transfer(pre_z(z)%z4, 0_int64), &
            t, transfer(pre_z(z)%z5, 0_int64), &
            t, transfer(pre_z(z)%z6, 0_int64), &
            t, transfer(pre_z(z)%z7, 0_int64), &
            t, transfer(pre_z(z)%z8, 0_int64), &
            t, transfer(pre_z(z)%z1_3, 0_int64), &
            t, transfer(pre_z(z)%z2_3, 0_int64), &
            t, transfer(pre_z(z)%z4_3, 0_int64), &
            t, transfer(pre_z(z)%z5_3, 0_int64), &
            t, transfer(pre_z(z)%z7_3, 0_int64), &
            t, transfer(pre_z(z)%zm1_3, 0_int64), &
            t, transfer(pre_z(z)%zm2_3, 0_int64), &
            t, transfer(pre_z(z)%zm4_3, 0_int64), &
            t, transfer(pre_z(z)%zm5_3, 0_int64), &
            t, transfer(pre_z(z)%zm7_3, 0_int64), &
            t, transfer(pre_z(z)%z7_6, 0_int64), &
            t, transfer(pre_z(z)%z1_5, 0_int64), &
            t, transfer(pre_z(z)%z2_5, 0_int64), &
            t, transfer(pre_z(z)%z3_5, 0_int64), &
            t, transfer(pre_z(z)%z4_5, 0_int64), &
            t, transfer(pre_z(z)%z1_2, 0_int64), &
            t, transfer(pre_z(z)%z3_2, 0_int64), &
            t, transfer(pre_z(z)%zm1_2, 0_int64), &
            t, transfer(pre_z(z)%zm1_4, 0_int64), &
            t, transfer(pre_z(z)%zm3_2, 0_int64), &
            t, transfer(pre_z(z)%logz, 0_int64), &
            t, transfer(pre_z(z)%sqlogz, 0_int64), &
            t, transfer(pre_z(z)%logz_3_2, 0_int64), &
            t, transfer(pre_z(z)%z0p475, 0_int64), &
            t, transfer(pre_z(z)%zp1_3_2, 0_int64), &
            t, transfer(pre_z(z)%zm0p267, 0_int64)
      end do
   end subroutine emit_pre_z_table

   integer(int64) function next_prng64(s1, s2)
      integer(int64), intent(inout) :: s1, s2
      integer(int64) :: b63
      ! Overflow-free 64-bit bit stream from two Schrage-safe int64 Lehmer LCGs.
      s1 = mod(48271_int64 * s1, 2147483647_int64)
      s2 = mod(69621_int64 * s2, 2147483399_int64)
      b63 = ishft(ieor(s1, s2), 63)
      next_prng64 = ior(b63, ior(ishft(s1, 32), s2))
   end function next_prng64

   subroutine emit_math_io_sections(unit, ed, s1, s2)
      integer, intent(in) :: unit
      integer(int64), intent(in) :: ed(:)
      integer(int64), intent(inout) :: s1, s2
      integer(int64) :: fmt_extra(18), bx
      character(len=26) :: fstr
      character(len=1) :: t
      character(len=64) :: toks(22)
      character(len=96) :: vlines(6)
      real(dp) :: val
      real(dp), target :: arr(8)
      real(dp), pointer :: pvec(:)
      integer :: k, ierr, ok, n, m

      t = achar(9)
      do k = 1, size(ed)
         val = transfer(ed(k), val)
         call double_to_str(val, fstr)
         write(unit, '(A,A,Z16.16,A,A,A,A)') "MATH_IO_FMT", t, ed(k), t, &
            "|", fstr, "|"
      end do

      fmt_extra = [ &
         transfer(1.0_dp + 2.0_dp**(-17), 0_int64), &
         transfer(1.0_dp + 3.0_dp * 2.0_dp**(-17), 0_int64), &
         transfer(-(1.0_dp + 2.0_dp**(-17)), 0_int64), &
         transfer(1.0_dp - 2.0_dp**(-53), 0_int64), &
         transfer(0.1_dp, 0_int64), &
         transfer(0.73_dp, 0_int64), &
         transfer(10.5_dp, 0_int64), &
         transfer(-10.5_dp, 0_int64), &
         transfer(1.0e-105_dp, 0_int64), &
         transfer(-1.2345678901234567e120_dp, 0_int64), &
         int(Z'54B249AD2594C37C', int64), &
         int(Z'54B249AD2594C37D', int64), &
         int(Z'D4B249AD2594C37C', int64), &
         int(Z'D4B249AD2594C37D', int64), &
         int(Z'2B617F7D4ED8C33D', int64), &
         int(Z'2B617F7D4ED8C33E', int64), &
         int(Z'AB617F7D4ED8C33D', int64), &
         int(Z'AB617F7D4ED8C33E', int64) ]
      do k = 1, size(fmt_extra)
         val = transfer(fmt_extra(k), val)
         call double_to_str(val, fstr)
         write(unit, '(A,A,Z16.16,A,A,A,A)') "MATH_IO_FMT", t, fmt_extra(k), &
            t, "|", fstr, "|"
      end do
      do k = 1, 100
         bx = next_prng64(s1, s2)
         val = transfer(bx, val)
         call double_to_str(val, fstr)
         write(unit, '(A,A,Z16.16,A,A,A,A)') "MATH_IO_FMT", t, bx, t, &
            "|", fstr, "|"
      end do

      toks = [ character(len=64) :: &
         "0.0", "-0.0", "+1.5", "1.5D-2", "1.5d-2", &
         "9.9999999999999997-106", "-1.2345678901234567+120", &
         "1.7976931348623157+308", "4.9406564584124654-324", &
         "   42.25   ", "Infinity", "-Infinity", "Inf", "NaN", &
         "1.0D400", "1.0D-400", &
         "1.00000000000000011102230246251565404236316680908203125", &
         "1.00000000000000033306690738754696212708950042724609375", &
         "", "   ", "abc", "1.2.3" ]
      do k = 1, size(toks)
         val = 0.0_dp
         call str_to_double(trim(toks(k)), val, ierr)
         if (k == 19) call str_to_double("", val, ierr)
         if (k == 20) call str_to_double("   ", val, ierr)
         ok = 0
         if (ierr == 0) ok = 1
         bx = 0_int64
         if (ok == 1) bx = transfer(val, 0_int64)
         if (k == 20) then
            write(unit, '(A,A,A,A,I0,A,Z16.16)') "MATH_IO_DBL", t, "|   |", &
               t, ok, t, bx
         else
            write(unit, '(A,A,A,A,A,A,I0,A,Z16.16)') "MATH_IO_DBL", t, "|", &
               trim(toks(k)), "|", t, ok, t, bx
         end if
      end do

      vlines = [ character(len=96) :: &
         "1.0D0 -2.5d1 3.0e2", &
         " 0.1 9.9999999999999997-106 -1.2345678901234567+120 ", &
         "Infinity -Infinity NaN -0.0", &
         "4.9406564584124654-324 1.7976931348623157+308", &
         "-1.5 2.25 -0.125 16.0 32.5 -64.75", &
         "1.0 abc 3.0" ]
      do k = 1, size(vlines)
         arr = 0.0_dp
         pvec => arr
         call str_to_vector(trim(vlines(k)), pvec, n, ierr)
         ok = 0
         if (ierr == 0) ok = 1
         if (ok == 0) n = 0
         write(unit, '(A,A,A,A,A,A,I0,A,I0)', advance='no') "MATH_IO_VEC", t, &
            "|", trim(vlines(k)), "|", t, ok, t, n
         do m = 1, n
            write(unit, '(A,Z16.16)', advance='no') t, transfer(arr(m), 0_int64)
         end do
         write(unit, *)
      end do
   end subroutine emit_math_io_sections

   subroutine quad_unpack(q, hi, lo)
      real(qp), intent(in) :: q
      integer(int64), intent(out) :: hi, lo
      integer(int64) :: w(2)
      w = transfer(q, w)
      lo = w(1)
      hi = w(2)
   end subroutine quad_unpack

   real(qp) function quad_pack(hi, lo)
      integer(int64), intent(in) :: hi, lo
      integer(int64) :: w(2)
      w(1) = lo
      w(2) = hi
      quad_pack = transfer(w, quad_pack)
   end function quad_pack

   subroutine eval_quad_bin(a, b, radd, rsub, rmul, rdiv)
      real(qp), intent(in) :: a, b
      real(qp), intent(out) :: radd, rsub, rmul, rdiv
      radd = a + b
      rsub = a - b
      rmul = a * b
      rdiv = a / b
   end subroutine eval_quad_bin

   subroutine emit_quad_sections(unit)
      integer, intent(in) :: unit
      integer(int64) :: q_hi(14), q_lo(14), d_vec(15), q2d_hi(16), q2d_lo(16)
      integer(int64) :: h1, l1, h2, l2, h3, l3, h4, l4
      integer :: i, j, p_exps(7)
      real(qp) :: qa, qb, radd, rsub, rmul, rdiv, rp
      real(dp) :: xd
      character(len=1) :: t
      t = achar(9)

      q_hi = [ &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'3FFF000000000000', int64), int(Z'C000400000000000', int64), &
         int(Z'0001000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'7FFF000000000000', int64), int(Z'FFFF000000000000', int64), &
         int(Z'7FFF800000000000', int64), int(Z'FFFF800000000000', int64), &
         int(Z'7FFF800000000000', int64), int(Z'7FFF000000000000', int64), &
         int(Z'FFFF000000000000', int64), int(Z'FFFF800000000000', int64) ]
      q_lo = [ &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000001', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000005', int64), &
         int(Z'0000000000000005', int64), int(Z'0000000000000001', int64), &
         int(Z'0000000000000007', int64), int(Z'0000000000000007', int64) ]

      do i = 1, size(q_hi)
         qa = quad_pack(q_hi(i), q_lo(i))
         do j = 1, size(q_hi)
            qb = quad_pack(q_hi(j), q_lo(j))
            call eval_quad_bin(qa, qb, radd, rsub, rmul, rdiv)
            call quad_unpack(radd, h1, l1)
            call quad_unpack(rsub, h2, l2)
            call quad_unpack(rmul, h3, l3)
            call quad_unpack(rdiv, h4, l4)
            write(unit, '(A,6(A,Z16.16,Z16.16))') "QUAD_BIN", &
               t, q_hi(i), q_lo(i), t, q_hi(j), q_lo(j), &
               t, h1, l1, t, h2, l2, t, h3, l3, t, h4, l4
         end do
      end do

      p_exps = [ -3, -2, -1, 0, 1, 2, 3 ]
      do i = 1, size(q_hi)
         qa = quad_pack(q_hi(i), q_lo(i))
         do j = 1, size(p_exps)
            rp = qa ** p_exps(j)
            call quad_unpack(rp, h1, l1)
            write(unit, '(A,A,Z16.16,Z16.16,A,I0,A,Z16.16,Z16.16)') &
               "QUAD_POWI", t, q_hi(i), q_lo(i), t, p_exps(j), t, h1, l1
         end do
      end do

      do i = 1, size(q_hi)
         qa = quad_pack(q_hi(i), q_lo(i))
         radd = -qa
         rsub = abs(qa)
         call quad_unpack(radd, h1, l1)
         call quad_unpack(rsub, h2, l2)
         write(unit, '(A,3(A,Z16.16,Z16.16))') "QUAD_UNARY", &
            t, q_hi(i), q_lo(i), t, h1, l1, t, h2, l2
      end do

      d_vec = [ &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'0000000000000001', int64), int(Z'800FFFFFFFFFFFFF', int64), &
         int(Z'0010000000000000', int64), int(Z'3FF0000000000000', int64), &
         int(Z'C004000000000000', int64), int(Z'7FEFFFFFFFFFFFFF', int64), &
         int(Z'FFEFFFFFFFFFFFFF', int64), int(Z'7FF0000000000000', int64), &
         int(Z'FFF0000000000000', int64), int(Z'7FF8000000000000', int64), &
         int(Z'FFF8000000000013', int64), int(Z'7FF0000000000001', int64), &
         int(Z'FFF400000000002A', int64) ]
      do i = 1, size(d_vec)
         xd = transfer(d_vec(i), xd)
         qa = real(xd, qp)
         call quad_unpack(qa, h1, l1)
         write(unit, '(A,A,Z16.16,A,Z16.16,Z16.16)') "QUAD_D2Q", t, &
            d_vec(i), t, h1, l1
      end do

      q2d_hi = [ &
         int(Z'0000000000000000', int64), int(Z'8000000000000000', int64), &
         int(Z'3BCC000000000000', int64), int(Z'3BCD000000000000', int64), &
         int(Z'3BCD800000000000', int64), int(Z'3FCEFFFFFFFFFFFF', int64), &
         int(Z'3FFF000000000000', int64), int(Z'3FFF000000000000', int64), &
         int(Z'43FF000000000000', int64), int(Z'C3FF000000000000', int64), &
         int(Z'7FFF000000000000', int64), int(Z'FFFF000000000000', int64), &
         int(Z'7FFF800000000000', int64), int(Z'FFFF800000000013', int64), &
         int(Z'7FFF000000000001', int64), int(Z'FFFF000000000000', int64) ]
      q2d_lo = [ &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'FFFFFFFFFF000000', int64), &
         int(Z'0800000000000000', int64), int(Z'1800000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000000', int64), &
         int(Z'0000000000000000', int64), int(Z'0000000000000005', int64), &
         int(Z'0000000000000007', int64), int(Z'0000000000000009', int64) ]
      do i = 1, size(q2d_hi)
         qa = quad_pack(q2d_hi(i), q2d_lo(i))
         xd = real(qa, dp)
         write(unit, '(A,A,Z16.16,Z16.16,A,Z16.16)') "QUAD_Q2D", t, &
            q2d_hi(i), q2d_lo(i), t, transfer(xd, 0_int64)
      end do
   end subroutine emit_quad_sections

end program gen_math_r2_oracles
