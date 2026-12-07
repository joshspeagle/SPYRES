c SPDX-License-Identifier: GPL-3.0-or-later
c
c adipls gensr oracle driver (Issue #1301, #171).
c
c Links MESA 26.4.1's built libadipls.a and calls the library's own
c derive, deriv2, leq, aramax, vinta, danorm, lir, derivk, vintk,
c lininh4, lininh and eiginh (both directions), gravpo and testri on fixed inputs, writing inputs and results as IEEE-754
c binary64 hex records "REC <name> <n> <hex>...".
c
      subroutine orec(iout,tag,a,n)
      implicit double precision(a-h,o-z)
      character*(*) tag
      dimension a(n)
      write(iout,'(a,1x,a,1x,i4)',advance='no') 'REC', tag, n
      do i=1,n
        write(iout,'(1x,z16.16)',advance='no') a(i)
      end do
      write(iout,'(a)') ''
      return
      end
c
      subroutine rhsdrv(x,fd,finh,ifd,nd)
      implicit double precision(a-h,o-z)
      dimension fd(ifd,*),finh(*)
      fd(1,1)=2.d0+x*(0.9d0-x*0.35d0)
      fd(1,2)=0.3d0*(1.d0-0.5d0*x*x)
      fd(2,1)=-0.4d0*x
      fd(2,2)=-1.5d0+0.2d0*x+0.01d0*nd
      return
      end
c
      subroutine rhsdr2(x,fd,finh,ifd,nd)
      implicit double precision(a-h,o-z)
      dimension fd(ifd,*),finh(*)
      fd(1,1)=2.d0+x*(0.9d0-x*0.35d0)
      fd(1,2)=0.3d0*(1.d0-0.5d0*x*x)
      fd(2,1)=-0.4d0*x
      fd(2,2)=-1.5d0+0.2d0*x+0.01d0*nd
      finh(1)=0.2d0+0.1d0*x
      finh(2)=-0.3d0*x
      finh(3)=0.05d0
      finh(4)=0.15d0*x+0.01d0*nd
      return
      end
c
      subroutine rhsdr3(x,fd,finh,ifd,nd)
      implicit double precision(a-h,o-z)
      dimension fd(ifd,*),finh(*)
      fd(1,1)=0.3d0+0.2d0*x
      fd(1,2)=1.1d0-0.3d0*x*x
      fd(2,1)=-1.4d0+0.5d0*x+0.01d0*nd
      fd(2,2)=-0.2d0*x
      return
      end
c
      program adipls_gensr_oracle
      implicit double precision(a-h,o-z)
      dimension a(36),b(12),x(12),f(40),yv(40),xs(12),yi(24),zi(12)
      dimension yo(2),y(24),dy(24),d(12),e(12),yl(4,8),ylf(32),xl(8)
      character*256 out_path
      dimension xg(10),yg(2,10),aag(10,10),ypg(1,10),yrg(2,10)
      dimension xt(10),yt(2,10),yrt(2,10),aat(10,10),dat(8)
      dimension tmp(2,10)
      common/worksp/ wrk(10,64)
      common/xarr1/ xa1(64)
      common/xarr2/ xa2(64)
      common/rhsdat/ el,ell,alb,els,el1
      external rhsdrv, rhsdr2, rhsdr3
      common/clscon/ icls
      common/cstdio/ istdin, istdou, istdpr, istder
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      iout = 20
      istdpr = 0
      istdou = 6
      eprufl = 1.d-30
      call get_command_argument(1, out_path)
      open(iout, file=trim(out_path), status='replace')
      write(iout,'(a)') '# MESA r26.4.1 ADIPLS gensr oracle output'//
     *  ' (linked libadipls.a, #1301)'
c derive, deriv2
      do n=1,12
        x(n)=0.05d0*(n-1)+0.003d0*sin(1.7d0*n)
        y(n)=exp(x(n))*cos(3.d0*x(n))+0.1d0*n
      end do
      call derive(x,y,d,12,1,1,1,1)
      call deriv2(x,y,e,12,1,1,1,1)
      call orec(iout,'DV_X',x,12)
      call orec(iout,'DV_Y',y,12)
      call orec(iout,'DV_D1',d,12)
      call orec(iout,'DV_D2',e,12)
c leq
      do i=1,36
        a(i)=sin(1.3d0*i)+0.1d0*cos(0.7d0*i*i)
      end do
      do i=1,12
        b(i)=cos(0.9d0*i)
      end do
      call orec(iout,'LEQ_A',a,36)
      call orec(iout,'LEQ_B',b,12)
      call leq(a,b,5,2,6,5,det)
      call orec(iout,'LEQ_A_OUT',a,36)
      call orec(iout,'LEQ_B_OUT',b,12)
      yo(1)=det
      call orec(iout,'LEQ_DET',yo,1)
c aramax
      do n=1,12
        xs(n)=0.1d0*(n-1)+0.01d0*sin(2.d0*n)
        f(n)=-(xs(n)-0.55d0)**2+0.3d0*sin(5.d0*xs(n))
      end do
      call orec(iout,'AR_X',xs,12)
      call orec(iout,'AR_A',f,12)
      call aramax(xs,f,1,12,xe,ae,d2)
      yo(1)=xe
      call orec(iout,'AR_XE',yo,1)
      yo(1)=ae
      call orec(iout,'AR_AE',yo,1)
      yo(1)=d2
      call orec(iout,'AR_D2',yo,1)
c vinta
      do n=1,12
        x(n)=0.07d0*(n-1)+0.005d0*sin(3.d0*n)
      end do
      do i=1,40
        f(i)=exp(-0.3d0*i)*cos(0.5d0*i)+1.d0
      end do
      call orec(iout,'VA_X',x,12)
      call orec(iout,'VA_F',f,40)
      call zero(yv,40)
      call vinta(x,f,yv,9,1,1)
      call orec(iout,'VA_Y9',yv,40)
      call zero(yv,40)
      call vinta(x,f,yv,10,2,2)
      call orec(iout,'VA_Y10',yv,40)
c danorm
      yo(1)=danorm(f,7)
      call orec(iout,'DN_R',yo,1)
c lir
      do n=1,8
        zi(n)=0.2d0*(n-1)+0.02d0*sin(1.d0*n)
      end do
      do i=1,24
        yi(i)=sin(0.37d0*i)+0.5d0
      end do
      call orec(iout,'LI_Z',zi,8)
      call orec(iout,'LI_Y',yi,24)
      do ic=1,6
        z=0.05d0+0.27d0*(ic-1)
        call lir(z,zi,yo,yi,2,2,8,1,inter)
        call orec(iout,'LI_O',yo,2)
        yo(1)=inter
        call orec(iout,'LI_I',yo,1)
      end do
c derivk, vintk
      do n=1,10
        x(n)=0.09d0*(n-1)+0.004d0*sin(2.3d0*n)
      end do
      do i=1,24
        y(i)=sin(0.41d0*i)+0.3d0*cos(0.13d0*i*i)
      end do
      call orec(iout,'DK_X',x,10)
      call orec(iout,'DK_Y',y,24)
      ii=2
      call derivk(x,y,dy,ii,10,2,2,2)
      call orec(iout,'DK_D',dy,20)
      yo(1)=ii
      call orec(iout,'DK_II',yo,1)
      do i=1,24
        y(i)=y(i)*1.5d0+0.2d0
      end do
      ii=2
      call derivk(x,y,dy,ii,10,2,2,0)
      call orec(iout,'DK_D2',dy,20)
      do i=1,24
        yv(i)=0.d0
      end do
      yv(1)=0.25d0
      yv(2)=-0.5d0
      ii=2
      call vintk(x,y,yv,ii,10,2,2,3)
      call orec(iout,'VK_Y',yv,20)
      yo(1)=ii
      call orec(iout,'VK_II',yo,1)
      ii=2
      call vintk(x,y,yv,ii,10,2,2,0)
      call orec(iout,'VK_Y2',yv,20)
c lininh4
      do n=1,8
        xl(n)=0.11d0*(n-1)+0.005d0*sin(2.9d0*n)
        do i=1,4
          yl(i,n)=0
        end do
      end do
      yl(1,1)=1.d0
      yl(2,1)=0.5d0
      yl(3,1)=-0.25d0
      yl(4,1)=0.75d0
      call lininh4(xl,yl,rhsdrv,2,4,2,1,1,8)
      k=0
      do n=1,8
        do i=1,4
          k=k+1
          ylf(k)=yl(i,n)
        end do
      end do
      call orec(iout,'LH_X',xl,8)
      call orec(iout,'LH_Y',ylf,32)
c lininh forward (isn=1 from x(1)) and backward (isn=-1 from x(5))
      do n=1,8
        do i=1,4
          yl(i,n)=0
        end do
      end do
      yl(1,1)=1.d0
      yl(2,1)=0.5d0
      yl(3,1)=-0.25d0
      yl(4,1)=0.75d0
      call lininh(xl,yl,rhsdr2,2,4,2,1,1,8)
      call flat(yl,ylf)
      call orec(iout,'LI_FY',ylf,32)
      do n=1,8
        do i=1,4
          yl(i,n)=0
        end do
      end do
      yl(1,5)=1.d0
      yl(2,5)=0.5d0
      yl(3,5)=-0.25d0
      yl(4,5)=0.75d0
      call lininh(xl(5),yl(1,5),rhsdr2,2,4,2,-1,5,5)
      call flat(yl,ylf)
      call orec(iout,'LI_BY',ylf,32)
c eiginh forward (isn=1 from x(1)) and backward (isn=-1 from x(5), as
c shtint.c.d.f:140 calls it); the classification count is icls
      do n=1,8
        do i=1,4
          yl(i,n)=0
        end do
      end do
      yl(1,1)=1.d0
      yl(2,1)=0.5d0
      call eiginh(xl,yl,rhsdr3,2,4,1,1,1,8)
      call flat(yl,ylf)
      call orec(iout,'EI_FY',ylf,32)
      yo(1)=icls
      call orec(iout,'EI_FC',yo,1)
      do n=1,8
        do i=1,4
          yl(i,n)=0
        end do
      end do
      yl(1,5)=1.d0
      yl(2,5)=0.5d0
      call eiginh(xl(5),yl(1,5),rhsdr3,2,4,1,-1,5,5)
      call flat(yl,ylf)
      call orec(iout,'EI_BY',ylf,32)
      yo(1)=icls
      call orec(iout,'EI_BC',yo,1)
c gravpo: three admissible meshes and the icry = -1 return
      el=2.d0
      ell=el*(el+1.d0)
      alb=1.d0
      els=ell
      el1=el-1.d0
      do n=1,10
        xg(n)=0.1d0*(n-1)+0.004d0*sin(2.3d0*n)
        yg(1,n)=exp(-xg(n))*cos(2.d0*xg(n))+0.05d0*n
        yg(2,n)=sin(1.9d0*xg(n))+0.3d0
        aag(1,n)=1.2d0+0.1d0*cos(1.1d0*n)
        aag(2,n)=0.8d0+0.1d0*sin(0.7d0*n)
        aag(3,n)=0.6d0+0.05d0*n
        aag(4,n)=-0.4d0+0.07d0*cos(1.3d0*n)
        aag(5,n)=0.9d0+0.05d0*sin(1.7d0*n)
        aag(6,n)=77.d0
        aag(7,n)=77.d0
        aag(8,n)=77.d0
        aag(9,n)=77.d0
        aag(10,n)=1.d0+0.02d0*n
      end do
      xg(1)=0.d0
      call orec(iout,'GP_X',xg,10)
      call orec(iout,'GP_Y',yg,20)
      call orec(iout,'GP_AA',aag,100)
      call gcase(iout,'GP1',xg,yg,aag,9,1,1.d0,tmp)
      call gcase(iout,'GP2',xg,yg,aag,9,2,1.d0,tmp)
      call gcase(iout,'GP3',xg,yg,aag,10,2,-1.d0,tmp)
      call gcase(iout,'GP4',xg,yg,aag,9,2,-1.d0,tmp)
c gravpo with x(1) > 0 (nc = 1 start)
      xg(1)=0.02d0
      call orec(iout,'GP_X2',xg,10)
      call gcase(iout,'GP5',xg,yg,aag,9,1,1.d0,tmp)
      call gcase(iout,'GP6',xg,yg,aag,10,2,-1.d0,tmp)
c testri: el > 1e-6, thinned, and el = 0
      do n=1,10
        xt(n)=0.1d0*n
        yt(1,n)=cos(1.1d0*xt(n))+0.2d0
        yt(2,n)=sin(0.9d0*xt(n))
        yrt(1,n)=yt(1,n)+1.d-3*sin(3.d0*n)
        yrt(2,n)=yt(2,n)-2.d-3*cos(2.d0*n)
      end do
      call orec(iout,'TR_X',xt,10)
      call orec(iout,'TR_Y',yt,20)
      call orec(iout,'TR_YRI',yrt,20)
      call tcase(iout,'TR1',xt,yt,yrt,aag,10,1,2.d0,0.d0)
      call tcase(iout,'TR2',xt,yt,yrt,aag,10,2,2.d0,0.d0)
      call tcase(iout,'TR3',xt,yt,yrt,aag,10,1,0.d0,0.d0)
c accepted Richardson solutions (dsgrcp > 0, adipls.c.d.f:2309-2311),
c with x(1) > 0 and then x(1) = 0 (nc = 1 and nc = 2, :2234-2237)
      call tcase(iout,'TR4',xt,yt,yrt,aag,10,1,2.d0,0.1d0)
      call tcase(iout,'TR5',xt,yt,yrt,aag,10,2,0.d0,0.1d0)
      xt(1)=0.d0
      call orec(iout,'TR_X0',xt,10)
      call tcase(iout,'TR6',xt,yt,yrt,aag,10,1,2.d0,0.d0)
      call tcase(iout,'TR7',xt,yt,yrt,aag,10,1,2.d0,0.1d0)
      call tcase(iout,'TR8',xt,yt,yrt,aag,10,2,0.d0,0.1d0)
      call isweep(iout)
      close(iout)
      end
c
c  Calls that reach glibc libm through Fortran intrinsics (exp, log, pow,
c  sin, cos, atan2) in rnmean, xlmult, sclasl, ieigst and iclcon, on inputs
c  where crlibm and glibc round differently (found by search, #1301).
      subroutine isweep(iout)
      implicit double precision(a-h,o-z)
      dimension a(60),b(60),ys(2,2),xs2(2),yo(100),imv(4)
      dimension am(2,2),cc(2,4),yy(4),al(2),tv(24),rr(3),w(2),q(3)
      dimension q4(10)
      common/clscon/ icls
      do n=1,60
        a(n)=sin(1.7d0*n)+0.3d0*cos(0.9d0*n)
      end do
      call orec(iout,'RN_A',a,60)
      imv(1)=65
      imv(2)=77
      imv(3)=31
      imv(4)=101
      do k=1,4
        imean=imv(k)
        call rnmean(a,b,60,1,1,imean)
        rr(1)=imean
        call orec(iout,'RN_I',rr,1)
        call orec(iout,'RN_B',b,60)
      end do
c  xlmult, icxm = 1: log(ax), log(ay), exp(xml)
      q(1)=0.7545938667902385d0
      q(2)=0.8779619297468517d0
      q(3)=6.67330477456084d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=1.1017123932992372d0
      q(2)=1.6090227763460032d0
      q(3)=4.449807007197834d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=1.1435526936619729d0
      q(2)=0.694340850111445d0
      q(3)=2.770807586175347d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=2.410713387697296d0
      q(2)=1.4091322683909857d0
      q(3)=1.3051894159248894d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=3.109249758421996d0
      q(2)=3.0852310016346993d0
      q(3)=3.673944844540527d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=0.592963353218344d0
      q(2)=1.239652506842412d0
      q(3)=3.8204485141548137d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=1.3297107450013081d0
      q(2)=0.6954031070084798d0
      q(3)=4.251554282985271d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=2.691344985188902d0
      q(2)=1.436101808033986d0
      q(3)=4.621932658352728d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=2.566485085558073d0
      q(2)=0.8832589465171148d0
      q(3)=5.067030936222205d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
c  xlmult, icxm = 1, inputs where log(ay) differs between libraries
      q(1)=1.2124612235466017d0
      q(2)=1.2510214587521922d0
      q(3)=4.161021934694593d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=2.1117637801086806d0
      q(2)=2.866033987123972d0
      q(3)=4.157525711552085d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
      q(1)=2.8873935330124567d0
      q(2)=1.482790356236236d0
      q(3)=0.542021940520029d0
      call orec(iout,'XL1_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),1,ierr)
      w(2)=ierr
      call orec(iout,'XL1',w,2)
c  xlmult, icxm = 0: pow(ax, el)
      q(1)=0.73d0
      q(2)=0.12504981284417874d0
      q(3)=4.131866764003594d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=0.22240537690130938d0
      q(3)=6.130349023004533d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=2.358830610492175d0
      q(3)=3.3639487482433195d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=4.038046299533406d0
      q(3)=7.783455654398608d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=3.6193423547537775d0
      q(3)=3.150974424301385d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=1.7765475949654284d0
      q(3)=10.842610259117025d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=3.166188084488346d0
      q(3)=9.287544691540095d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
      q(1)=0.73d0
      q(2)=0.8802698393817247d0
      q(3)=9.884568828341752d0
      call orec(iout,'XL0_IN',q,3)
      w(1)=xlmult(q(1),q(2),q(3),0,ierr)
      w(2)=ierr
      call orec(iout,'XL0',w,2)
c  sclasl, plane case: exp(el*(x(n)-x(nev1))) with x(nev1) = 0
      q(1)=3.1064417990073396d0
      xs2(1)=-0.9947501889450217d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=1.9453111913283356d0
      xs2(1)=-0.8616317857777224d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=8.124733038239317d0
      xs2(1)=-0.16830289918778119d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=4.835931172903282d0
      xs2(1)=-0.27947452560509833d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=2.6523728868776866d0
      xs2(1)=-0.5302838120205408d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=4.966591249358045d0
      xs2(1)=-0.5630462996296748d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=7.072651770683082d0
      xs2(1)=-0.5554201655285996d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
      q(1)=3.0361963055934202d0
      xs2(1)=-0.014024012929317542d0
      xs2(2)=0.d0
      call orec(iout,'SC_P_IN',q,1)
      call orec(iout,'SC_P_X',xs2,2)
      ys(1,1)=1.1d0
      ys(2,1)=-0.6d0
      ys(1,2)=0.4d0
      ys(2,2)=0.9d0
      call sclasl(xs2,ys,2,2,2,2,1,q(1),1)
      call orec(iout,'SC_P',ys,4)
c  iclcon called directly: atan2 (ie<1) and log (ie>1) branches, on
c  inputs where glibc and crlibm differ and the count of zeros flips
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=-0.5648379677772827d0
      q4(6)=0.5d0
      q4(7)=1.2186133061307265d0
      q4(8)=0.7970042560962984d0
      q4(9)=0.9689855696311078d0
      q4(10)=0.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=7.169180619870018d0
      q4(6)=0.5d0
      q4(7)=1.2186133061307265d0
      q4(8)=0.7970042560962984d0
      q4(9)=0.9689855696311078d0
      q4(10)=0.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=-1.1841424571398258d0
      q4(6)=0.5d0
      q4(7)=3.348121584644287d0
      q4(8)=-0.5845764905483892d0
      q4(9)=-0.5421225601881867d0
      q4(10)=0.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=0.5349921624360214d0
      q4(6)=1.8231169574748607d0
      q4(7)=0.167340214131383d0
      q4(8)=0.6210649428041349d0
      q4(9)=-1.5060765463874082d0
      q4(10)=2.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=0.6914717708932799d0
      q4(6)=1.5502073401831256d0
      q4(7)=0.07167051755582081d0
      q4(8)=0.912109472584732d0
      q4(9)=-2.535450199307224d0
      q4(10)=2.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
      q4(1)=0.3d0
      q4(2)=-0.9d0
      q4(3)=1.1d0
      q4(4)=-0.2d0
      q4(5)=0.696522575090075d0
      q4(6)=2.026234037388253d0
      q4(7)=0.017382003409670378d0
      q4(8)=0.9434368160801007d0
      q4(9)=-3.822806763560597d0
      q4(10)=2.0d0
      am(1,1)=q4(1)
      am(2,1)=q4(2)
      am(1,2)=q4(3)
      am(2,2)=q4(4)
      al(1)=q4(6)
      al(2)=q4(7)
      cc(1,1)=q4(8)
      cc(1,2)=q4(9)
      ie=nint(q4(10))
      call orec(iout,'ICL_IN',q4,10)
      w(1)=iclcon(0.d0,am,q4(5),al,cc,ie)
      call orec(iout,'ICL',w,1)
c  ieigst and iclcon: oscillatory, degenerate and two real roots
      am(1,1)=0.3d0
      am(2,1)=-0.9d0
      am(1,2)=1.1d0
      am(2,2)=-0.2d0
      tv(1)=0.9378384546911536d0
      tv(2)=-0.38626160141944343d0
      tv(3)=-0.14942474224273394d0
      tv(4)=0.6977617518674353d0
      tv(5)=-0.4054089588367856d0
      tv(6)=1.040041786446076d0
      tv(7)=-0.0662806393694384d0
      tv(8)=-1.0611328091217278d0
      tv(9)=1.0462067664345194d0
      tv(10)=-0.7390231919116155d0
      tv(11)=0.17731221387128215d0
      tv(12)=-0.5655326640709866d0
      nt=12
      call orec(iout,'EG_A',am,4)
      call orec(iout,'EG_T',tv,nt)
      yy0=1.0d0
      yy1=0.0d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=-0.7d0
      yy1=1.3d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.45d0
      yy1=0.8d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      am(1,1)=0.6d0
      am(2,1)=-0.2d0
      am(1,2)=0.8d0
      am(2,2)=-0.2d0
      tv(1)=-0.17385492565979943d0
      tv(2)=0.20558746046987153d0
      tv(3)=-0.7887757353016986d0
      tv(4)=0.2600389337141138d0
      tv(5)=-0.49012059090665405d0
      tv(6)=0.8976952291132789d0
      tv(7)=0.5174898946282018d0
      tv(8)=-0.84574708943508d0
      tv(9)=-0.8828026727285401d0
      tv(10)=-0.8737019793680719d0
      tv(11)=-0.7990443693865312d0
      tv(12)=-0.6892356651400307d0
      nt=12
      call orec(iout,'EG_A',am,4)
      call orec(iout,'EG_T',tv,nt)
      yy0=1.0d0
      yy1=0.0d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=-0.7d0
      yy1=1.3d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.45d0
      yy1=0.8d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      am(1,1)=0.7d0
      am(2,1)=0.3d0
      am(1,2)=0.5d0
      am(2,2)=-0.4d0
      tv(1)=-1.1789780899500484d0
      tv(2)=0.5239430270112702d0
      tv(3)=0.06971364362192123d0
      tv(4)=-0.4374844417583683d0
      tv(5)=0.7007399704883281d0
      tv(6)=-0.9392839320780939d0
      tv(7)=0.326127144244424d0
      tv(8)=0.31417156902111687d0
      tv(9)=-0.3405196223083059d0
      tv(10)=-0.8870155391683221d0
      tv(11)=-0.4451966440789584d0
      tv(12)=-0.18625690905399894d0
      tv(13)=1.1376449607533947d0
      tv(14)=0.034918683416635954d0
      tv(15)=0.0702117108936644d0
      tv(16)=-0.3241889773728548d0
      tv(17)=-1.1246593752437835d0
      tv(18)=0.16714058589419567d0
      tv(19)=-0.1465650608377047d0
      tv(20)=1.020340688524492d0
      tv(21)=0.08871857646222292d0
      tv(22)=0.989733290812205d0
      tv(23)=-0.377596238601693d0
      tv(24)=0.41614612490190384d0
      nt=24
      call orec(iout,'EG_A',am,4)
      call orec(iout,'EG_T',tv,nt)
      yy0=1.0d0
      yy1=0.0d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=-0.7d0
      yy1=1.3d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.45d0
      yy1=0.8d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.10535031873971334d0
      yy1=-0.6003963415876621d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.034453755972481126d0
      yy1=-0.6481392143878815d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.22794019443702584d0
      yy1=0.35306712086884384d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=-0.048464787215761085d0
      yy1=-0.16203356804902014d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=0.32012140477723916d0
      yy1=0.9130638443939774d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
      yy0=-0.13789295520433242d0
      yy1=-0.3482969411253931d0
      q(1)=yy0
      q(2)=yy1
      call orec(iout,'EG_Y0',q,2)
      do n=1,nt
        yy(1)=yy0
        yy(2)=yy1
        call ieigst(am,yy,tv(n),1,al,cc,ie)
        icl=iclcon(0.d0,am,tv(n),al,cc,ie)
        yo(2*n-1)=yy(1)
        yo(2*n)=yy(2)
        b(n)=ie
        b(nt+n)=icl
      end do
      call orec(iout,'EG_Y',yo,2*nt)
      call orec(iout,'EG_I',b,2*nt)
c  varfrq: x**el, x**(-1-el) and epsufl**(1/(1+el)), el > 1
      call varsw(iout)
      call rotsw(iout)
      call rhssw(iout)
      return
      end
c
      subroutine varsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nv=60)
      dimension xv(nv),yv(3,nv),av(10,nv),dv(8),sv(2),p(12)
      common/rhsdat/ el,ell,alb,els,el1
      common/varcon/ ivarf,npvarf,kvarfc
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      epsprc=1.d-13
      epsufl=1.d-37
      epsofl=1.d0/epsufl
      eprufl=sqrt(epsufl)
      do j=1,8
        dv(j)=0.d0
      end do
      dv(7)=-1.d0
      call orec(iout,'VF_D',dv,8)
c  case 1: el=1.0, ivarf=1
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=1.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 2: el=1.0, ivarf=1
      p(1)=0.018553968548895433d0
      p(2)=0.27020281640277916d0
      p(3)=0.3282932041689768d0
      p(4)=-0.10193764166396607d0
      p(5)=-0.12404311318859945d0
      p(6)=1.0243822271376695d0
      p(7)=0.4084944787423007d0
      p(8)=0.3828681665574897d0
      p(9)=-0.19050641473261043d0
      p(10)=0.2003177685736526d0
      p(11)=0.06844085433101951d0
      p(12)=0.08563754777525176d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=1.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 3: el=2.0, ivarf=1
      p(1)=0.023378361325230305d0
      p(2)=0.15544338028133398d0
      p(3)=0.22989736494809113d0
      p(4)=-0.08304080360304006d0
      p(5)=-0.1539789461777818d0
      p(6)=1.0479113546967513d0
      p(7)=0.2757838966475758d0
      p(8)=0.23493261297119858d0
      p(9)=-0.22126937303742095d0
      p(10)=0.1803256535090425d0
      p(11)=0.1426270917899977d0
      p(12)=0.025585408567051826d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 4: el=2.0, ivarf=1
      p(1)=0.01485913337416128d0
      p(2)=0.48201478551142624d0
      p(3)=0.16319918537808678d0
      p(4)=-0.19365154685185665d0
      p(5)=0.10694392138891023d0
      p(6)=0.12938605074357815d0
      p(7)=0.3367878881652602d0
      p(8)=0.4044217771166043d0
      p(9)=0.013253502670882156d0
      p(10)=0.13904113875281074d0
      p(11)=0.26332556090431314d0
      p(12)=0.07765524536588816d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 5: el=2.0, ivarf=1
      p(1)=0.023721879397742472d0
      p(2)=0.46459989963238457d0
      p(3)=1.0466624860925513d0
      p(4)=-0.04312258620015047d0
      p(5)=-0.07722477370988207d0
      p(6)=0.8267554462546562d0
      p(7)=0.3361330951691386d0
      p(8)=0.28421223662430717d0
      p(9)=0.022085132682119923d0
      p(10)=0.10783299356641607d0
      p(11)=0.12336527723031433d0
      p(12)=-0.14933271997684913d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 6: el=2.0, ivarf=1
      p(1)=0.022026676803086467d0
      p(2)=0.49203914678077626d0
      p(3)=0.2721507034679089d0
      p(4)=0.0491472652217792d0
      p(5)=0.023463768630394566d0
      p(6)=0.9059744286115686d0
      p(7)=0.06701166554081756d0
      p(8)=0.39653295799004484d0
      p(9)=0.23168808882494185d0
      p(10)=0.29474640476881275d0
      p(11)=0.03835652305583339d0
      p(12)=0.11732973259397342d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 7: el=3.0, ivarf=1
      p(1)=0.023758949695166506d0
      p(2)=0.3609223851038587d0
      p(3)=0.6566071116013845d0
      p(4)=0.13730714943433925d0
      p(5)=0.22362452666400745d0
      p(6)=0.8135814143154357d0
      p(7)=0.2574774208793388d0
      p(8)=0.1766651279039871d0
      p(9)=0.05952846145102125d0
      p(10)=0.13995784361605004d0
      p(11)=0.06910796402817734d0
      p(12)=-0.122820560596436d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 8: el=3.0, ivarf=1
      p(1)=0.023034245563324868d0
      p(2)=0.412265683280675d0
      p(3)=0.9928844693845174d0
      p(4)=-0.19552026595794275d0
      p(5)=0.18116044724835373d0
      p(6)=0.29627899038923855d0
      p(7)=0.09218879922553735d0
      p(8)=0.3746789130165441d0
      p(9)=-0.03168235123560492d0
      p(10)=0.19152612905576377d0
      p(11)=0.13365773272142603d0
      p(12)=-0.1345151469866376d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 9: el=3.0, ivarf=1
      p(1)=0.014909097890880262d0
      p(2)=0.40017911780900967d0
      p(3)=0.9898432715139929d0
      p(4)=0.15251576064482292d0
      p(5)=0.00405194307366924d0
      p(6)=0.7927892447438898d0
      p(7)=0.4409371352854472d0
      p(8)=0.5396896379551018d0
      p(9)=0.1529060718135586d0
      p(10)=0.11327751462775854d0
      p(11)=0.1711670515061332d0
      p(12)=-0.09121105240805838d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 10: el=3.0, ivarf=1
      p(1)=0.014994087663282538d0
      p(2)=0.10785977552628767d0
      p(3)=0.9022906121129882d0
      p(4)=0.01459499030511624d0
      p(5)=0.14980962034637896d0
      p(6)=0.6824650072996579d0
      p(7)=0.23308587925296087d0
      p(8)=0.4629034287199758d0
      p(9)=-0.0232606852091487d0
      p(10)=0.07406154406585744d0
      p(11)=0.2799751026761294d0
      p(12)=-0.022995715095081054d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 11: el=6.9799999999999995, ivarf=1
      p(1)=0.01248736357228635d0
      p(2)=0.47582468121138677d0
      p(3)=0.7923563149648565d0
      p(4)=0.13225428732928857d0
      p(5)=0.11855892472714741d0
      p(6)=0.18409138833214447d0
      p(7)=0.46759238628252d0
      p(8)=0.4761556372406778d0
      p(9)=0.21944196333325527d0
      p(10)=0.13108486979652179d0
      p(11)=0.22806363864907703d0
      p(12)=0.08075671080180125d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        if(n.eq.2) xx=2.3089180630041888d-05
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 12: el=6.9799999999999995, ivarf=1
      p(1)=0.020846313766506412d0
      p(2)=0.018514709792565587d0
      p(3)=1.0384770036076232d0
      p(4)=0.2156145138139775d0
      p(5)=-0.12958103319742598d0
      p(6)=0.43574358021592285d0
      p(7)=0.05297758198928887d0
      p(8)=0.11239647219796592d0
      p(9)=0.14586245441258688d0
      p(10)=0.02995166550177922d0
      p(11)=0.27527980023450893d0
      p(12)=0.059805376050761166d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        if(n.eq.2) xx=2.3089180630041888d-05
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 13: el=6.9799999999999995, ivarf=1
      p(1)=0.020590541272271907d0
      p(2)=0.48552705391580653d0
      p(3)=1.0627552597488994d0
      p(4)=-0.0675678095791934d0
      p(5)=-0.14550281462488196d0
      p(6)=0.5360165709100589d0
      p(7)=0.1881513595761536d0
      p(8)=0.25956370753396707d0
      p(9)=-0.22183465953065112d0
      p(10)=0.2053763448679025d0
      p(11)=0.12477153074326189d0
      p(12)=0.02371410911791133d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 14: el=6.9799999999999995, ivarf=1
      p(1)=0.023324114948246526d0
      p(2)=0.4519182495085205d0
      p(3)=1.006861631993196d0
      p(4)=-0.23759919159657578d0
      p(5)=0.15091283498663166d0
      p(6)=0.9917032249976488d0
      p(7)=0.46990226998705575d0
      p(8)=0.2693374668216322d0
      p(9)=0.010166808511809844d0
      p(10)=0.10431626709282966d0
      p(11)=0.1614655680974261d0
      p(12)=0.139621282933065d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 15: el=2.0700000000000003, ivarf=1
      p(1)=0.022980330297820158d0
      p(2)=0.11132486197561914d0
      p(3)=0.9925746460105576d0
      p(4)=0.15408249257735718d0
      p(5)=0.22563962649825775d0
      p(6)=0.9873185884069285d0
      p(7)=0.16044214086412895d0
      p(8)=0.16194752725203135d0
      p(9)=0.17881788134155513d0
      p(10)=0.062311468530752034d0
      p(11)=0.09576843567064339d0
      p(12)=-0.049927225046923665d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0700000000000003d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 16: el=2.0700000000000003, ivarf=1
      p(1)=0.019851698740336092d0
      p(2)=0.19965767075032298d0
      p(3)=0.36201934082381904d0
      p(4)=-0.053837744022407485d0
      p(5)=-0.035623390367912344d0
      p(6)=0.7605251310384723d0
      p(7)=0.028864178353003533d0
      p(8)=0.5405815528008587d0
      p(9)=0.11888971314618907d0
      p(10)=0.1808338591562065d0
      p(11)=0.14307980460884354d0
      p(12)=-0.0888274083449902d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0700000000000003d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 17: el=3.0, ivarf=2
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=2
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 18: el=2.0, ivarf=3
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=3
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 19: el=1.d-6, ivarf=1 (above the single-precision threshold)
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=1.d-6
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 20: el=1.d-6, ivarf=3
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=1.d-6
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=3
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 21: el=0, aa(3,1) just above 0.1d0
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      do n=1,nv
        av(3,n)=0.5d0
      end do
      av(3,1)=0.1000000001d0
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=0.d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
c  case 22: el=0, dgm1 just above 1.d-10
      p(1)=0.02385923832915536d0
      p(2)=0.49127728499732104d0
      p(3)=0.726526931698333d0
      p(4)=-0.17076022831823318d0
      p(5)=-0.15952312238962219d0
      p(6)=1.0233739408028253d0
      p(7)=0.0976672231324408d0
      p(8)=0.34998976642752033d0
      p(9)=0.1817174565161367d0
      p(10)=0.2933724824993497d0
      p(11)=0.0595054168731601d0
      p(12)=-0.07355378771305743d0
      do n=1,nv
        nf=n-1
        xx=p(1)*nf+p(2)*p(1)*p(1)*nf*nf
        if(n.eq.1) xx=0.d0
        xv(n)=xx
        yv(1,n)=p(3)+p(4)*xx+p(5)*xx*xx
        yv(2,n)=p(6)+p(7)*xx
        yv(3,n)=p(8)+p(9)*xx
        av(1,n)=1.d0+p(10)*xx
        av(2,n)=0.8d0+p(11)*xx
        av(3,n)=0.6d0+0.05d0*nf
        av(4,n)=-0.4d0+p(12)*xx
        av(5,n)=0.9d0+0.3d0*xx*xx
        do j=6,9
          av(j,n)=0.d0
        end do
        av(10,n)=1.d0
      end do
      do n=2,nv
        av(3,n)=1.000000006d-10*xv(n)
      end do
      av(3,1)=0.5d0
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      el=0.d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      kvarfc=2
      sig=2.5d0
      sv(1)=el
      sv(2)=ivarf
      call orec(iout,'VF_IN',sv,2)
      call varfrq(xv,yv,dv,av,sig,3,10,nv,1,sigv)
      sv(1)=sigv
      sv(2)=ivarf
      call orec(iout,'VF_S',sv,2)
      return
      end
c
      subroutine flat(yl,ylf)
      implicit double precision(a-h,o-z)
      dimension yl(4,8),ylf(32)
      k=0
      do n=1,8
        do i=1,4
          k=k+1
          ylf(k)=yl(i,n)
        end do
      end do
      return
      end
c
      subroutine gcase(iout,tag,xg,yg,aag,nn,iasn,d7,ypg)
      implicit double precision(a-h,o-z)
      character*(*) tag
      character*8 t2
      dimension xg(10),yg(2,10),aag(10,10),ypg(2,10),dat(8),b(11)
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      do i=1,8
        dat(i)=0
      end do
      dat(7)=d7
      do n=1,10
        ypg(1,n)=0
        ypg(2,n)=0
      end do
      dsig=0
      icry=0
      call gravpo(xg,yg,dat,aag,0.d0,2,10,nn,iasn,dsig,ypg,2,icry)
      do n=1,10
        b(n)=ypg(1,n)
      end do
      b(11)=dsig
      call orec(iout,tag//'_YP',b,11)
      b(1)=icry
      call orec(iout,tag//'_ICRY',b,1)
      return
      end
c
      subroutine tcase(iout,tag,xt,yt,yrt,aat,nn,iasn,elv,dgp)
      implicit double precision(a-h,o-z)
      character*(*) tag
      dimension xt(10),yt(2,10),yrt(2,10),aat(10,10),b(3)
      dsolrc=0
      isigcv=0
      istatus=0
      call testri(xt,yt,yrt,2,2,nn,iasn,aat,10,elv,2,3,0.5d0,0.51d0,
     *  dgp,dsolrc,isigcv,istatus,0)
      b(1)=dsolrc
      b(2)=isigcv
      b(3)=istatus
      call orec(iout,tag,b,3)
      return
      end
c
c  Link stubs: testri lives in the adipls driver object, which references
c  these three routines (modmod, spcout_adi, resdif). MESA supplies them in
c  its astero module; they are never called here.
      subroutine modmod
      return
      end
c
      subroutine spcout_adi
      return
      end
c
      subroutine resdif
      return
      end
c  rotation kernels: x**2., q**2. and freq**2. are pow calls (-O0 build)
      subroutine rotsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=12)
      dimension y(2,nn),aa(10,nn),omg(nn),xg(nn),d1(nn),d1as(nn)
      dimension yh(2),zk(1),ap(1),aq(20),f(2),fd(2,3),h(1),hd(2,2)
      dimension rin(40),rout(30)
      common/csumma/ cs(50)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      do j=1,50
        cs(j)=0.d0
      end do
      cs(2)=1.989d33
      cs(3)=6.96d10
      cs(20)=2.2d0
      x=0.621449126680992d0
      yh(1)=0.36459336973867096d0
      yh(2)=0.2636325879899357d0
      aq(1)=0.4816399211727254d0
      aq(2)=0.7908132350444698d0
      aq(3)=0.26909069525785834d0
      aq(4)=0.29637244631244736d0
      aq(5)=0.6717417836498618d0
      aq(6)=0.0d0
      aq(7)=0.0d0
      aq(8)=0.0d0
      aq(9)=0.0d0
      aq(10)=0.0d0
      do j=11,20
        aq(j)=0.d0
      end do
      rin(1)=x
      rin(2)=yh(1)
      rin(3)=yh(2)
      rin(4)=aq(1)
      rin(5)=aq(2)
      rin(6)=aq(3)
      rin(7)=aq(4)
      rin(8)=aq(5)
      call orec(iout,'RH_IN',rin,8)
      call rhskdbh(x,yh,zk,ap,aq,f,fd,h,hd,2,1)
      rout(1)=f(1)
      rout(2)=f(2)
      rout(3)=fd(1,1)
      rout(4)=fd(2,1)
      rout(5)=fd(1,2)
      rout(6)=fd(2,2)
      call orec(iout,'RH',rout,6)
      x=0.962555567831417d0
      yh(1)=0.6921130456631518d0
      yh(2)=0.4934919847798591d0
      aq(1)=0.6252247136317441d0
      aq(2)=1.0598834072239178d0
      aq(3)=0.24372396347104347d0
      aq(4)=0.19292369515163404d0
      aq(5)=0.5530521000321863d0
      aq(6)=0.0d0
      aq(7)=0.0d0
      aq(8)=0.0d0
      aq(9)=0.0d0
      aq(10)=0.0d0
      do j=11,20
        aq(j)=0.d0
      end do
      rin(1)=x
      rin(2)=yh(1)
      rin(3)=yh(2)
      rin(4)=aq(1)
      rin(5)=aq(2)
      rin(6)=aq(3)
      rin(7)=aq(4)
      rin(8)=aq(5)
      call orec(iout,'RH_IN',rin,8)
      call rhskdbh(x,yh,zk,ap,aq,f,fd,h,hd,2,1)
      rout(1)=f(1)
      rout(2)=f(2)
      rout(3)=fd(1,1)
      rout(4)=fd(2,1)
      rout(5)=fd(1,2)
      rout(6)=fd(2,2)
      call orec(iout,'RH',rout,6)
      x=0.8135018566397149d0
      yh(1)=0.16781857867272787d0
      yh(2)=0.8824946599703669d0
      zk(1)=0.37647288832007686d0
      aq(1)=0.5072890611153578d0
      aq(2)=1.3386767173952085d0
      aq(3)=0.020291156698401026d0
      aq(4)=0.11575338302258714d0
      aq(5)=0.0d0
      aq(6)=0.5423555243536287d0
      aq(7)=0.6615793193868569d0
      aq(8)=0.49313246100084684d0
      aq(9)=0.12629568370003785d0
      aq(10)=0.5012370597932682d0
      aq(11)=0.632184460480242d0
      aq(12)=0.6360485994325424d0
      aq(13)=1.0710747104196354d0
      aq(14)=2.0d0
      aq(15)=0.6795822482240295d0
      aq(16)=0.0d0
      aq(17)=0.5548370425953253d0
      aq(18)=0.37409038897002056d0
      aq(19)=0.0d0
      aq(20)=0.0d0
      rin(1)=x
      rin(2)=yh(1)
      rin(3)=yh(2)
      rin(4)=zk(1)
      rin(5)=aq(1)
      rin(6)=aq(2)
      rin(7)=aq(3)
      rin(8)=aq(4)
      rin(9)=aq(5)
      rin(10)=aq(6)
      rin(11)=aq(7)
      rin(12)=aq(8)
      rin(13)=aq(9)
      rin(14)=aq(10)
      rin(15)=aq(11)
      rin(16)=aq(12)
      rin(17)=aq(13)
      rin(18)=aq(14)
      rin(19)=aq(15)
      rin(20)=aq(16)
      rin(21)=aq(17)
      rin(22)=aq(18)
      rin(23)=aq(19)
      rin(24)=aq(20)
      call orec(iout,'SP_IN',rin,24)
      call rhskdbsph(x,yh,zk,ap,aq,f,fd,h,hd,2,1)
      rout(1)=f(1)
      rout(2)=f(2)
      rout(3)=fd(1,1)
      rout(4)=fd(2,1)
      rout(5)=fd(1,2)
      rout(6)=fd(2,2)
      rout(7)=fd(1,3)
      rout(8)=fd(2,3)
      call orec(iout,'SP',rout,8)
      x=0.9930661629233085d0
      yh(1)=0.9997924841084305d0
      yh(2)=0.05557896875280732d0
      zk(1)=0.07929934525191717d0
      aq(1)=1.0433167666236265d0
      aq(2)=1.4318373400834177d0
      aq(3)=0.17557406240102222d0
      aq(4)=0.25871887212735023d0
      aq(5)=0.0d0
      aq(6)=0.19074012616944813d0
      aq(7)=0.5199326477738817d0
      aq(8)=0.5003201684263736d0
      aq(9)=0.27039026904082253d0
      aq(10)=0.9090048302402294d0
      aq(11)=0.4860550037564756d0
      aq(12)=0.6151179546050308d0
      aq(13)=0.7810447712677022d0
      aq(14)=2.0d0
      aq(15)=0.9939348921576544d0
      aq(16)=0.0d0
      aq(17)=0.34203251949281d0
      aq(18)=0.5223855348308688d0
      aq(19)=0.0d0
      aq(20)=0.0d0
      rin(1)=x
      rin(2)=yh(1)
      rin(3)=yh(2)
      rin(4)=zk(1)
      rin(5)=aq(1)
      rin(6)=aq(2)
      rin(7)=aq(3)
      rin(8)=aq(4)
      rin(9)=aq(5)
      rin(10)=aq(6)
      rin(11)=aq(7)
      rin(12)=aq(8)
      rin(13)=aq(9)
      rin(14)=aq(10)
      rin(15)=aq(11)
      rin(16)=aq(12)
      rin(17)=aq(13)
      rin(18)=aq(14)
      rin(19)=aq(15)
      rin(20)=aq(16)
      rin(21)=aq(17)
      rin(22)=aq(18)
      rin(23)=aq(19)
      rin(24)=aq(20)
      call orec(iout,'SP_IN',rin,24)
      call rhskdbsph(x,yh,zk,ap,aq,f,fd,h,hd,2,1)
      rout(1)=f(1)
      rout(2)=f(2)
      rout(3)=fd(1,1)
      rout(4)=fd(2,1)
      rout(5)=fd(1,2)
      rout(6)=fd(2,2)
      rout(7)=fd(1,3)
      rout(8)=fd(2,3)
      call orec(iout,'SP',rout,8)
      el=2.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.7783296548968544d0
      y(2,1)=0.903620646304369d0
      aa(1,1)=0.6797499231884705d0
      aa(5,1)=0.8314241018483643d0
      omg(1)=0.10144454303502864d0
      y(1,2)=0.980376193688953d0
      y(2,2)=1.0889684860904452d0
      aa(1,2)=1.2387369126248555d0
      aa(5,2)=1.1753707096763724d0
      omg(2)=0.10153812224686469d0
      y(1,3)=0.41251264173123586d0
      y(2,3)=0.7442977264518262d0
      aa(1,3)=1.3740208694697211d0
      aa(5,3)=1.1246884774834691d0
      omg(3)=0.10582329758656141d0
      y(1,4)=0.9259755463598978d0
      y(2,4)=1.1192648976287234d0
      aa(1,4)=1.4438622981719398d0
      aa(5,4)=1.4443857985790114d0
      omg(4)=0.1069798392346793d0
      y(1,5)=0.6413370469777113d0
      y(2,5)=0.7806782258432277d0
      aa(1,5)=0.5879480041274356d0
      aa(5,5)=1.4320731872791925d0
      omg(5)=0.10046675369988858d0
      y(1,6)=1.0564231040902874d0
      y(2,6)=0.48152589174355925d0
      aa(1,6)=1.2017647847773811d0
      aa(5,6)=1.449817409635759d0
      omg(6)=0.10966129795099955d0
      y(1,7)=1.2633741683323176d0
      y(2,7)=1.1266051427275348d0
      aa(1,7)=0.7369892638651593d0
      aa(5,7)=0.657779989500203d0
      omg(7)=0.10458460460681143d0
      y(1,8)=1.039848898491808d0
      y(2,8)=0.3663622420936256d0
      aa(1,8)=0.6813858775604884d0
      aa(5,8)=1.3908176244669783d0
      omg(8)=0.10318969345318764d0
      y(1,9)=0.9673465947183106d0
      y(2,9)=0.4644013917008662d0
      aa(1,9)=1.173668510898995d0
      aa(5,9)=0.9754298719122466d0
      omg(9)=0.10588085342363d0
      y(1,10)=1.2886001108442868d0
      y(2,10)=0.249958001762201d0
      aa(1,10)=1.0199548164772088d0
      aa(5,10)=0.748186259157837d0
      omg(10)=0.10871805491708118d0
      y(1,11)=0.9629541942743929d0
      y(2,11)=0.41452316861892985d0
      aa(1,11)=1.1294414151618744d0
      aa(5,11)=0.5875716469886105d0
      omg(11)=0.10160212486836118d0
      y(1,12)=0.6924456123367773d0
      y(2,12)=0.23479014878960097d0
      aa(1,12)=1.067501893163754d0
      aa(5,12)=1.3942797829680433d0
      omg(12)=0.10493735593244626d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=2.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.6412488254188737d0
      y(2,1)=0.26558836251212553d0
      aa(1,1)=0.7885706667720161d0
      aa(5,1)=0.8922106289004139d0
      omg(1)=0.10977136726444352d0
      y(1,2)=0.9135255255837709d0
      y(2,2)=0.2627730809910724d0
      aa(1,2)=0.6241823839911547d0
      aa(5,2)=1.0272249973829801d0
      omg(2)=0.10511772950657909d0
      y(1,3)=1.1113590095001362d0
      y(2,3)=0.8410959010014436d0
      aa(1,3)=1.0677683291062008d0
      aa(5,3)=1.397524962360772d0
      omg(3)=0.10156982872547617d0
      y(1,4)=1.079976101622442d0
      y(2,4)=0.38038507541632555d0
      aa(1,4)=0.5321244059612096d0
      aa(5,4)=0.5795427716130774d0
      omg(4)=0.10640487481690619d0
      y(1,5)=1.1813361677379286d0
      y(2,5)=1.1112280814115192d0
      aa(1,5)=0.8126803396463506d0
      aa(5,5)=0.8239321169052135d0
      omg(5)=0.1067894875248097d0
      y(1,6)=0.5573215793172157d0
      y(2,6)=0.5403015430938409d0
      aa(1,6)=0.7758562548248029d0
      aa(5,6)=0.6327251295506602d0
      omg(6)=0.10656288126478232d0
      y(1,7)=0.5421280701508977d0
      y(2,7)=0.833983564278507d0
      aa(1,7)=0.8202919605413687d0
      aa(5,7)=0.9337423159241871d0
      omg(7)=0.10216759097899006d0
      y(1,8)=0.5617615269576612d0
      y(2,8)=0.4056974880184346d0
      aa(1,8)=1.2805710944587712d0
      aa(5,8)=1.1858893992770698d0
      omg(8)=0.10206704149683747d0
      y(1,9)=0.600436069154298d0
      y(2,9)=0.7558524690751611d0
      aa(1,9)=1.4720754323540102d0
      aa(5,9)=0.5596128371089338d0
      omg(9)=0.10018064033989968d0
      y(1,10)=1.201808294111929d0
      y(2,10)=0.2099104918393208d0
      aa(1,10)=0.8542570506329881d0
      aa(5,10)=1.085123542398092d0
      omg(10)=0.10072759144329063d0
      y(1,11)=0.9189639473494122d0
      y(2,11)=0.3864137101062373d0
      aa(1,11)=1.3544638434824194d0
      aa(5,11)=0.7582035264174947d0
      omg(11)=0.100671424551724d0
      y(1,12)=0.6620976407262484d0
      y(2,12)=0.28611888764036203d0
      aa(1,12)=0.9198872065623995d0
      aa(5,12)=0.9908586054801811d0
      omg(12)=0.10129078868814455d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=0.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=1.2346247865735966d0
      y(2,1)=0.5149485655536898d0
      aa(1,1)=0.620363545092089d0
      aa(5,1)=1.4808172988090356d0
      omg(1)=0.10423388348038937d0
      y(1,2)=0.4629457082123349d0
      y(2,2)=1.1262928129230596d0
      aa(1,2)=1.109066538305197d0
      aa(5,2)=0.9563087453282304d0
      omg(2)=0.10857792113874755d0
      y(1,3)=0.34491869984938245d0
      y(2,3)=0.6444508351090819d0
      aa(1,3)=0.6076064780719901d0
      aa(5,3)=0.5063897515404039d0
      omg(3)=0.1019346131090674d0
      y(1,4)=0.683925988434051d0
      y(2,4)=0.35657601184380755d0
      aa(1,4)=0.658862682217647d0
      aa(5,4)=0.9994466342224784d0
      omg(4)=0.10077622818010255d0
      y(1,5)=1.2552893372740903d0
      y(2,5)=0.5889197660596075d0
      aa(1,5)=1.3273281502518504d0
      aa(5,5)=1.0954249875508453d0
      omg(5)=0.1098652825714391d0
      y(1,6)=1.0693968212438312d0
      y(2,6)=1.1515719569100162d0
      aa(1,6)=0.6359126058407032d0
      aa(5,6)=1.388970902538547d0
      omg(6)=0.1086398241108304d0
      y(1,7)=0.34004069539414855d0
      y(2,7)=0.9637112741464666d0
      aa(1,7)=1.2021464019461572d0
      aa(5,7)=1.2178810226016585d0
      omg(7)=0.10693405698897843d0
      y(1,8)=0.990321702275393d0
      y(2,8)=0.25962840237591095d0
      aa(1,8)=0.6597292187382682d0
      aa(5,8)=0.8719334022378616d0
      omg(8)=0.10337867847088118d0
      y(1,9)=1.2587742177064214d0
      y(2,9)=0.5059985735611647d0
      aa(1,9)=1.4240203952458252d0
      aa(5,9)=0.5200261871079578d0
      omg(9)=0.10184481355773589d0
      y(1,10)=0.6865443159933164d0
      y(2,10)=0.5322384553157531d0
      aa(1,10)=1.317232779106967d0
      aa(5,10)=0.6644047605770709d0
      omg(10)=0.10039293594458035d0
      y(1,11)=1.16969273967467d0
      y(2,11)=0.6434421544134077d0
      aa(1,11)=1.2539141705878987d0
      aa(5,11)=0.5005433904932103d0
      omg(11)=0.10591117476797579d0
      y(1,12)=0.487524238525938d0
      y(2,12)=0.7677105304580352d0
      aa(1,12)=1.489496950526832d0
      aa(5,12)=1.4023725849694975d0
      omg(12)=0.10657802733944047d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=0.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.98036331941867d0
      y(2,1)=0.9455532449720694d0
      aa(1,1)=1.2125480323813358d0
      aa(5,1)=1.3646018003859253d0
      omg(1)=0.10976852272550373d0
      y(1,2)=0.5100891297828589d0
      y(2,2)=1.0952584549259459d0
      aa(1,2)=1.0821978411374686d0
      aa(5,2)=1.121620147850854d0
      omg(2)=0.10483798562782125d0
      y(1,3)=0.40627747236054673d0
      y(2,3)=0.5973261413648374d0
      aa(1,3)=1.4636134225689488d0
      aa(5,3)=1.1411249726197368d0
      omg(3)=0.10151270409870679d0
      y(1,4)=0.5571489050082103d0
      y(2,4)=0.7873139501349575d0
      aa(1,4)=0.7802039374652092d0
      aa(5,4)=0.7414463689062067d0
      omg(4)=0.10291300885210511d0
      y(1,5)=0.3461992935517855d0
      y(2,5)=0.35123007906627496d0
      aa(1,5)=0.708774815914619d0
      aa(5,5)=1.0554374540395037d0
      omg(5)=0.10210318566378206d0
      y(1,6)=0.7375467709066963d0
      y(2,6)=0.7317201732326506d0
      aa(1,6)=0.7298978490257146d0
      aa(5,6)=0.9735191584528718d0
      omg(6)=0.1092477537869528d0
      y(1,7)=0.50502510409446d0
      y(2,7)=0.5633781313283619d0
      aa(1,7)=0.5292591278627243d0
      aa(5,7)=0.7773197542511276d0
      omg(7)=0.108687417941314d0
      y(1,8)=0.8453034241024582d0
      y(2,8)=0.5616216115178352d0
      aa(1,8)=0.8064053921238183d0
      aa(5,8)=1.0730158460733423d0
      omg(8)=0.10836010347778921d0
      y(1,9)=0.747490350144147d0
      y(2,9)=0.2085806072729825d0
      aa(1,9)=1.0704135793509928d0
      aa(5,9)=1.1817454584854037d0
      omg(9)=0.10634100621194349d0
      y(1,10)=1.0268240614584248d0
      y(2,10)=0.9946888603258124d0
      aa(1,10)=0.8475648538124071d0
      aa(5,10)=1.1981750232211503d0
      omg(10)=0.10431561345134839d0
      y(1,11)=0.6125342531066162d0
      y(2,11)=0.9887261255683d0
      aa(1,11)=0.770660205571689d0
      aa(5,11)=0.6625105244144278d0
      omg(11)=0.10436632550587302d0
      y(1,12)=1.1603241495297247d0
      y(2,12)=0.2525824429331995d0
      aa(1,12)=1.1739399306314078d0
      aa(5,12)=0.9750741107218528d0
      omg(12)=0.1045534878936211d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=3.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.4321787563026855d0
      y(2,1)=0.6961687869645807d0
      aa(1,1)=0.5098829694322672d0
      aa(5,1)=0.8047984254847244d0
      omg(1)=0.1090355516880811d0
      y(1,2)=1.2151118738869344d0
      y(2,2)=0.7108506688622573d0
      aa(1,2)=1.2414100190928616d0
      aa(5,2)=0.5612330962954569d0
      omg(2)=0.10139920663418596d0
      y(1,3)=0.4961493541493421d0
      y(2,3)=0.9725952386729564d0
      aa(1,3)=0.7041758767036588d0
      aa(5,3)=0.6264692464935793d0
      omg(3)=0.10741028248545367d0
      y(1,4)=0.940642881534917d0
      y(2,4)=1.178925053710147d0
      aa(1,4)=0.8266592362331746d0
      aa(5,4)=0.8506108928988659d0
      omg(4)=0.10867582711228231d0
      y(1,5)=1.1713421776957134d0
      y(2,5)=1.0590144040157687d0
      aa(1,5)=1.3281454271422497d0
      aa(5,5)=0.9685701054072837d0
      omg(5)=0.10009411103916736d0
      y(1,6)=1.1618005840634456d0
      y(2,6)=1.0630274568608566d0
      aa(1,6)=1.0013847827196996d0
      aa(5,6)=0.7920996404506377d0
      omg(6)=0.10469611617895618d0
      y(1,7)=0.8822752658822628d0
      y(2,7)=0.5306810622796729d0
      aa(1,7)=0.5317749614765996d0
      aa(5,7)=1.1516793012314248d0
      omg(7)=0.10199456477676043d0
      y(1,8)=1.0687757216947682d0
      y(2,8)=0.487318389545393d0
      aa(1,8)=0.8208544014132196d0
      aa(5,8)=0.8182953479144043d0
      omg(8)=0.107906411995291d0
      y(1,9)=1.2541465807015668d0
      y(2,9)=0.23471820243196523d0
      aa(1,9)=0.6117546264147449d0
      aa(5,9)=0.7578533235628511d0
      omg(9)=0.10752456518644024d0
      y(1,10)=0.9754977234937476d0
      y(2,10)=0.45919497068514986d0
      aa(1,10)=1.33686778166649d0
      aa(5,10)=1.2709974130944357d0
      omg(10)=0.10850841685549051d0
      y(1,11)=0.5220591902542453d0
      y(2,11)=0.6724843172921005d0
      aa(1,11)=0.8515840614247661d0
      aa(5,11)=0.5957735661311649d0
      omg(11)=0.10821766624672755d0
      y(1,12)=0.9884954126831433d0
      y(2,12)=1.1375145157314572d0
      aa(1,12)=1.4173696035306507d0
      aa(5,12)=0.964916634064229d0
      omg(12)=0.10745545142260392d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=3.0d0
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.3058790480088452d0
      y(2,1)=0.2221657934083891d0
      aa(1,1)=0.6426498641241829d0
      aa(5,1)=0.7524794237638787d0
      omg(1)=0.10414301370526392d0
      y(1,2)=0.6854220075118997d0
      y(2,2)=1.0712880670296046d0
      aa(1,2)=0.8597585580114546d0
      aa(5,2)=1.1014626227250988d0
      omg(2)=0.10031106796479351d0
      y(1,3)=1.2310797165011056d0
      y(2,3)=0.4850844531615441d0
      aa(1,3)=0.844625535471507d0
      aa(5,3)=1.3463708610500298d0
      omg(3)=0.10956372142161452d0
      y(1,4)=1.279096210325122d0
      y(2,4)=0.488109287815149d0
      aa(1,4)=1.1484365549452331d0
      aa(5,4)=0.5901868434996412d0
      omg(4)=0.10734908334872266d0
      y(1,5)=0.8835690072174847d0
      y(2,5)=0.7359522913689553d0
      aa(1,5)=1.3080093197369607d0
      aa(5,5)=0.7632218401292722d0
      omg(5)=0.1095297003330231d0
      y(1,6)=1.1861455399955665d0
      y(2,6)=1.1717050333199917d0
      aa(1,6)=1.347261143716137d0
      aa(5,6)=1.459617410053915d0
      omg(6)=0.10974942939509913d0
      y(1,7)=0.9386199214104294d0
      y(2,7)=0.8182060301781562d0
      aa(1,7)=0.7016357367581324d0
      aa(5,7)=1.1603347086423441d0
      omg(7)=0.10075090179803134d0
      y(1,8)=0.6512831163046435d0
      y(2,8)=0.6339116557531392d0
      aa(1,8)=0.9426481802038178d0
      aa(5,8)=1.1506085730711808d0
      omg(8)=0.10457865655914449d0
      y(1,9)=0.43842479841047316d0
      y(2,9)=0.3813489179051603d0
      aa(1,9)=1.3623433312105735d0
      aa(5,9)=1.3853141609001012d0
      omg(9)=0.10453989238725168d0
      y(1,10)=0.5669203124395499d0
      y(2,10)=0.9151527660574188d0
      aa(1,10)=1.1845806600388789d0
      aa(5,10)=1.230397435351526d0
      omg(10)=0.10145301973387254d0
      y(1,11)=0.4209405639992562d0
      y(2,11)=0.8801368322179264d0
      aa(1,11)=0.6194130130254063d0
      aa(5,11)=0.8116946432481408d0
      omg(11)=0.10613179717393473d0
      y(1,12)=0.9055533321098101d0
      y(2,12)=1.1608718773824673d0
      aa(1,12)=1.3085543655345997d0
      aa(5,12)=1.1196218445417525d0
      omg(12)=0.10301397218373964d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      el=1.d-6
      do n=1,nn
        xg(n)=dble(n-1)/dble(nn-1)
        do j=1,10
          aa(j,n)=0.d0
        end do
      end do
      y(1,1)=0.3058790480088452d0
      y(2,1)=0.2221657934083891d0
      aa(1,1)=0.6426498641241829d0
      aa(5,1)=0.7524794237638787d0
      omg(1)=0.10414301370526392d0
      y(1,2)=0.6854220075118997d0
      y(2,2)=1.0712880670296046d0
      aa(1,2)=0.8597585580114546d0
      aa(5,2)=1.1014626227250988d0
      omg(2)=0.10031106796479351d0
      y(1,3)=1.2310797165011056d0
      y(2,3)=0.4850844531615441d0
      aa(1,3)=0.844625535471507d0
      aa(5,3)=1.3463708610500298d0
      omg(3)=0.10956372142161452d0
      y(1,4)=1.279096210325122d0
      y(2,4)=0.488109287815149d0
      aa(1,4)=1.1484365549452331d0
      aa(5,4)=0.5901868434996412d0
      omg(4)=0.10734908334872266d0
      y(1,5)=0.8835690072174847d0
      y(2,5)=0.7359522913689553d0
      aa(1,5)=1.3080093197369607d0
      aa(5,5)=0.7632218401292722d0
      omg(5)=0.1095297003330231d0
      y(1,6)=1.1861455399955665d0
      y(2,6)=1.1717050333199917d0
      aa(1,6)=1.347261143716137d0
      aa(5,6)=1.459617410053915d0
      omg(6)=0.10974942939509913d0
      y(1,7)=0.9386199214104294d0
      y(2,7)=0.8182060301781562d0
      aa(1,7)=0.7016357367581324d0
      aa(5,7)=1.1603347086423441d0
      omg(7)=0.10075090179803134d0
      y(1,8)=0.6512831163046435d0
      y(2,8)=0.6339116557531392d0
      aa(1,8)=0.9426481802038178d0
      aa(5,8)=1.1506085730711808d0
      omg(8)=0.10457865655914449d0
      y(1,9)=0.43842479841047316d0
      y(2,9)=0.3813489179051603d0
      aa(1,9)=1.3623433312105735d0
      aa(5,9)=1.3853141609001012d0
      omg(9)=0.10453989238725168d0
      y(1,10)=0.5669203124395499d0
      y(2,10)=0.9151527660574188d0
      aa(1,10)=1.1845806600388789d0
      aa(5,10)=1.230397435351526d0
      omg(10)=0.10145301973387254d0
      y(1,11)=0.4209405639992562d0
      y(2,11)=0.8801368322179264d0
      aa(1,11)=0.6194130130254063d0
      aa(5,11)=0.8116946432481408d0
      omg(11)=0.10613179717393473d0
      y(1,12)=0.9055533321098101d0
      y(2,12)=1.1608718773824673d0
      aa(1,12)=1.3085543655345997d0
      aa(5,12)=1.1196218445417525d0
      omg(12)=0.10301397218373964d0
      rin(1)=el
      call orec(iout,'D1_IN',rin,1)
      call orec(iout,'D1_Y',y,2*nn)
      call orec(iout,'D1_A',aa,10*nn)
      call orec(iout,'D1_O',omg,nn)
      call delta1(xg,y,d1,d1as,aa,omg,2.2d0,2,10,nn,el)
      call orec(iout,'D1',d1,nn)
      call orec(iout,'D1AS',d1as,nn)
      return
      end
c  adirhs: t**anres inhomogeneous terms (adirhs.c.d.f:150)
      subroutine rhssw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=12)
      dimension fd(4,4),finh(8),rin(8),rout(24),aav(10,nn)
      common/rhsdat/ el,ell,alb,els,el1,sig,anres,perfac,data(8),
     *  aa(10,nn)
      common/rotdat/ em, irotsl
      common/csexpc/ y11, y13, y21, y23, y31, y33, y41, y43,
     *  yt11, yt13, yt21, yt23, yt31, yt33, yt41, yt43,
     *  yt241, yt243, ytt41, ytt43
      common/sysord/ ii
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      em=0.d0
      irotsl=0
      icow=0
      iturpr=0
      iplneq=0
      iriche=0
      ii=4
      yt41=0.7d0
      yt43=-0.4d0
      do n=1,nn
        xx=dble(n-1)/dble(nn-1)
        aa(1,n)=1.d0+xx*xx
        aa(2,n)=0.5d0+0.2d0*xx
        aa(3,n)=1.6d0+0.01d0*xx
        aa(4,n)=0.3d0-0.2d0*xx
        aa(5,n)=3.d0-2.5d0*xx*xx
        aa(6,n)=1.d0
        aa(7,n)=0.d0
        aa(8,n)=0.d0
        aa(9,n)=0.d0
        aa(10,n)=1.d0+0.1d0*xx
      end do
      call orec(iout,'RA_AA',aa,10*nn)
      xq=0.3212595170859813d0
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=0.6d0
      el1=el-1.d0
      sig=2.5d0
      anres=1.9611113193372607d0
      do i=1,4
        do j=1,4
          fd(i,j)=0.d0
        end do
      end do
      do i=1,8
        finh(i)=0.d0
      end do
      rin(1)=xq
      rin(2)=5
      rin(3)=el
      rin(4)=anres
      call orec(iout,'RA_IN',rin,4)
      call adirhs(xq,fd,finh,4,5)
      k=0
      do j=1,4
        do i=1,4
          k=k+1
          rout(k)=fd(i,j)
        end do
      end do
      do i=1,8
        rout(16+i)=finh(i)
      end do
      call orec(iout,'RA',rout,24)
      xq=0.23115537431374417d0
      el=3.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=0.6d0
      el1=el-1.d0
      sig=2.5d0
      anres=0.4841335442323635d0
      do i=1,4
        do j=1,4
          fd(i,j)=0.d0
        end do
      end do
      do i=1,8
        finh(i)=0.d0
      end do
      rin(1)=xq
      rin(2)=8
      rin(3)=el
      rin(4)=anres
      call orec(iout,'RA_IN',rin,4)
      call adirhs(xq,fd,finh,4,8)
      k=0
      do j=1,4
        do i=1,4
          k=k+1
          rout(k)=fd(i,j)
        end do
      end do
      do i=1,8
        rout(16+i)=finh(i)
      end do
      call orec(iout,'RA',rout,24)
      xq=0.6943236927465142d0
      el=2.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=0.6d0
      el1=el-1.d0
      sig=2.5d0
      anres=2.9857258116324794d0
      do i=1,4
        do j=1,4
          fd(i,j)=0.d0
        end do
      end do
      do i=1,8
        finh(i)=0.d0
      end do
      rin(1)=xq
      rin(2)=3
      rin(3)=el
      rin(4)=anres
      call orec(iout,'RA_IN',rin,4)
      call adirhs(xq,fd,finh,4,3)
      k=0
      do j=1,4
        do i=1,4
          k=k+1
          rout(k)=fd(i,j)
        end do
      end do
      do i=1,8
        rout(16+i)=finh(i)
      end do
      call orec(iout,'RA',rout,24)
      xq=0.3d0
      el=0.0d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=0.6d0
      el1=el-1.d0
      sig=2.5d0
      anres=1.1d0
      do i=1,4
        do j=1,4
          fd(i,j)=0.d0
        end do
      end do
      do i=1,8
        finh(i)=0.d0
      end do
      rin(1)=xq
      rin(2)=6
      rin(3)=el
      rin(4)=anres
      call orec(iout,'RA_IN',rin,4)
      call adirhs(xq,fd,finh,4,6)
      k=0
      do j=1,4
        do i=1,4
          k=k+1
          rout(k)=fd(i,j)
        end do
      end do
      do i=1,8
        rout(16+i)=finh(i)
      end do
      call orec(iout,'RA',rout,24)
      return
      end
