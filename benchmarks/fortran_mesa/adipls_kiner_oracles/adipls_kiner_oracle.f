c SPDX-License-Identifier: GPL-3.0-or-later
c
c adipls kiner oracle driver (Issue #1175, #1191).
c
c Links MESA 26.4.1's built libadipls.a and evaluates kiner across
c valid non-UB branches, recording exact IEEE-754 binary64 hex values.
c
      program adipls_kiner_oracle
      implicit double precision (a-h,o-z)
      parameter (MAXN = 8, IYMAX = 8, IAAMAX = 10)
      dimension x(MAXN), y(IYMAX, MAXN), aa(IAAMAX, MAXN)
      common/cstdio/ istdin, istdou, istdpr, istder
      common/worksp/ wrk_space(20, 20000)
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      character*256 out_path, ver_path, ver_str
      integer iout, nargs, iver, ios, n, nn, ipl, iek

      iout = 20
      istdpr = -1
      epsprc = 1.d-13
      epsufl = 1.d-37
      epsofl = 1.d0 / epsufl
      eprufl = sqrt(epsufl)

      nargs = command_argument_count()
      if (nargs .lt. 1) then
        write(*,'(A)') 'usage: adipls_kiner_oracle <out.hex> [ver]'
        stop 1
      end if
      call get_command_argument(1, out_path)
      ver_str = '26.4.1'
      if (nargs .ge. 2) then
        call get_command_argument(2, ver_path)
        open(newunit=iver, file=trim(ver_path), status='old',
     *       action='read', iostat=ios)
        if (ios .eq. 0) then
          read(iver, '(A)', iostat=ios) ver_str
          close(iver)
        end if
      end if

      open(unit=iout, file=trim(out_path), status='replace',
     *     action='write')
      write(iout,'(A,A,A)') '# MESA ', trim(ver_str),
     *  ' ADIPLS kiner oracle output (linked libadipls.a, #1175)'
      write(iout,'(A)')
     *  '# CASE <lbl> <nn> <ipl> <iek> <el> <eprufl> <ekin> <x..> ...'

c     1. sph_nonrad_odd_ie1
      nn = 5
      x(1)=0.0d0; x(2)=0.12d0; x(3)=0.37d0; x(4)=0.68d0; x(5)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'sph_nonrad_odd_ie1', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     2. sph_nonrad_even_ie1
      nn = 6
      x(1)=0.0d0; x(2)=0.10d0; x(3)=0.35d0
      x(4)=0.60d0; x(5)=0.85d0; x(6)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'sph_nonrad_even_ie1', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     3. sph_nonrad_extrap_ie1
      nn = 6
      x(1)=0.0d0; x(2)=0.15d0; x(3)=0.30d0
      x(4)=0.50d0; x(5)=0.70d0; x(6)=0.92d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'sph_nonrad_extrap_ie1', x, y, aa, 1.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     4. sph_nonrad_interp_ie1
      nn = 6
      x(1)=0.0d0; x(2)=0.20d0; x(3)=0.45d0
      x(4)=0.75d0; x(5)=0.95d0; x(6)=1.15d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'sph_nonrad_interp_ie1', x, y, aa, 3.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     5. sph_rad_dec_ie1
      nn = 5
      x(1)=0.90d0; x(2)=0.70d0; x(3)=0.45d0; x(4)=0.20d0; x(5)=0.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'sph_rad_dec_ie1', x, y, aa, 0.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     6. pp_dec_ie0_y1_zero
      nn = 5
      x(1)=1.0d0; x(2)=0.75d0; x(3)=0.50d0; x(4)=0.25d0; x(5)=0.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 5) = 1.0d-20
      call run_one(iout, 'pp_dec_ie0_y1_zero', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 1, 0, eprufl)

c     7. pp_inc_ie1_clamp
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(2, 2) = -1.0d-25
      call run_one(iout, 'pp_inc_ie1_clamp', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 1, 1, eprufl)

c     8. nn2_nonrad_ie1
      nn = 2
      x(1)=0.2d0; x(2)=0.8d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'nn2_nonrad_ie1', x, y, aa, 1.5d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     9. nn2_rad_ie0
      nn = 2
      x(1)=0.0d0; x(2)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'nn2_rad_ie0', x, y, aa, 0.0d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

c     10. nn3_nonrad_ie1
      nn = 3
      x(1)=0.0d0; x(2)=0.4d0; x(3)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'nn3_nonrad_ie1', x, y, aa, 1.0d0,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     11. nn1_rad_ie0
      nn = 1
      x(1)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 1) = 0.0d0
      call run_one(iout, 'nn1_rad_ie0', x, y, aa, 0.0d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

c     12. nn1_nonrad_ie0
      nn = 1
      x(1)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 1) = 2.5d0
      call run_one(iout, 'nn1_nonrad_ie0', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

c     13. nn1_pp_ie0
      nn = 1
      x(1)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 1) = 1.0d-20
      call run_one(iout, 'nn1_pp_ie0', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 1, 0, eprufl)

c     14. el_sp_thresh_le (1.e-6 single precision -> radial)
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'el_sp_thresh_le', x, y, aa, 1.0d-6,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     15. el_sp_thresh_gt (1.0001e-6 -> nonradial)
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'el_sp_thresh_gt', x, y, aa, 1.0001d-6,
     *  IYMAX, IAAMAX, nn, 0, 1, eprufl)

c     16. nonrad_eprufl_zero
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 4) = 1.0d-20
      y(2, 2) = 1.0d-20
      call run_one(iout, 'nonrad_eprufl_zero', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

c     17. pp_el_zero_inf: el = 0 with iplneq = 1 gives elli = Inf
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'pp_el_zero_inf', x, y, aa, 0.0d0,
     *  IYMAX, IAAMAX, nn, 1, 0, eprufl)

c     18. pp_el_zero_y2_zero: Inf * 0 gives NaN in the integrand
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(2, 2) = 0.0d0
      call run_one(iout, 'pp_el_zero_y2_zero_nan', x, y, aa, 0.0d0,
     *  IYMAX, IAAMAX, nn, 1, 0, eprufl)

c     19. el_negative_radial: el .le. 1e-6 takes the radial branch
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      call run_one(iout, 'el_negative_radial', x, y, aa, -0.5d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

c     20. nonrad_nan_inf_y: NaN and Inf mode amplitudes propagate
      nn = 4
      x(1)=0.0d0; x(2)=0.30d0; x(3)=0.70d0; x(4)=1.0d0
      call fill_base(x, y, aa, nn, IYMAX, IAAMAX)
      y(1, 3) = transfer(int(z'7FF8000000000000', 8), 0.0d0)
      y(2, 2) = transfer(int(z'7FF0000000000000', 8), 0.0d0)
      call run_one(iout, 'nonrad_nan_inf_y', x, y, aa, 2.0d0,
     *  IYMAX, IAAMAX, nn, 0, 0, eprufl)

      close(iout)
      write(*,'(A,A)') 'wrote ', trim(out_path)
      end

      subroutine fill_base(x, y, aa, nn, iy, ia)
      implicit double precision (a-h,o-z)
      dimension x(nn), y(iy, nn), aa(ia, nn)
      integer nn, iy, ia, n, i
      do 10 n = 1, nn
        do 5 i = 1, iy
          y(i, n) = 0.0d0
    5   continue
        do 6 i = 1, ia
          aa(i, n) = 0.0d0
    6   continue
        y(1, n) = x(n) + 0.2d0
        y(2, n) = -1.5d0 * x(n) + 0.5d0
        aa(1, n) = 1.1d0 + 0.1d0 * dble(n)
        aa(5, n) = 2.5d0 - 0.2d0 * dble(n)
        aa(10, n) = 1.0d0 + 0.05d0 * dble(n)
   10 continue
      return
      end

      subroutine run_one(iout, lbl, x, y, aa, el, iy, ia, nn,
     *                   ipl, iek, epru)
      implicit double precision (a-h,o-z)
      dimension x(nn), y(iy, nn), aa(ia, nn)
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      character*(*) lbl
      integer iout, iy, ia, nn, ipl, iek, n
      iplneq = ipl
      iekinr = iek
      call kiner(x, y, aa, el, iy, ia, nn, ekin)
      write(iout,'(A,1X,A,1X,I0,1X,I0,1X,I0)', advance='no')
     *  'CASE', trim(lbl), nn, ipl, iek
      write(iout,'(1X,Z16.16,1X,Z16.16,1X,Z16.16)', advance='no')
     *  transfer(el, 0_8), transfer(epru, 0_8), transfer(ekin, 0_8)
      do 10 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(x(n), 0_8)
   10 continue
      do 20 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(y(1, n), 0_8)
   20 continue
      do 30 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(y(2, n), 0_8)
   30 continue
      do 40 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(aa(1, n), 0_8)
   40 continue
      do 50 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(aa(5, n), 0_8)
   50 continue
      do 60 n = 1, nn
        write(iout,'(1X,Z16.16)', advance='no') transfer(aa(10, n), 0_8)
   60 continue
      write(iout,'(A)') ''
      return
      end
