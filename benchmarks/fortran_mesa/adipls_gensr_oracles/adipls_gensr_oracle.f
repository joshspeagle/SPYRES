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
      return
      end
c
      subroutine varsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nv=60)
      dimension xv(nv),yv(3,nv),av(10,nv),dv(8),sv(2),elv(10),iv(10)
      common/rhsdat/ el,ell,alb,els,el1
      common/varcon/ ivarf,npvarf,kvarfc
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      epsprc=1.d-13
      epsufl=1.d-37
      epsofl=1.d0/epsufl
      eprufl=sqrt(epsufl)
      do n=1,nv
        xv(n)=0.0165d0*(n-1)+0.0021d0*sin(1.9d0*n)
        yv(1,n)=exp(-2.d0*xv(n))*cos(3.d0*xv(n))+0.2d0
        yv(2,n)=sin(2.3d0*xv(n))+0.4d0
        yv(3,n)=0.5d0*cos(1.4d0*xv(n))
        av(1,n)=1.2d0+0.1d0*cos(1.1d0*n)
        av(2,n)=0.8d0+0.1d0*sin(0.7d0*n)
        av(3,n)=0.6d0+0.05d0*n
        av(4,n)=-0.4d0+0.07d0*cos(1.3d0*n)
        av(5,n)=0.9d0+0.05d0*sin(1.7d0*n)
        av(6,n)=0.d0
        av(7,n)=0.d0
        av(8,n)=0.d0
        av(9,n)=0.d0
        av(10,n)=1.d0
      end do
      xv(1)=0.d0
      do j=1,8
        dv(j)=0.d0
      end do
      dv(7)=-1.d0
      call orec(iout,'VF_X',xv,nv)
      call orec(iout,'VF_Y',yv,3*nv)
      call orec(iout,'VF_AA',av,10*nv)
      call orec(iout,'VF_D',dv,8)
      elv(1)=2.d0
      elv(2)=3.d0
      elv(3)=2.37d0
      elv(4)=2.0700000000000003d0
      elv(5)=4.72d0
      elv(6)=6.9799999999999995d0
      elv(7)=2.d0
      elv(8)=1.5d0
      elv(9)=4.62d0
      iv(1)=1
      iv(2)=2
      iv(3)=1
      iv(4)=1
      iv(5)=1
      iv(6)=2
      iv(7)=3
      iv(8)=1
      iv(9)=2
      do ic=1,9
        el=elv(ic)
        ell=el*(el+1.d0)
        els=sqrt(ell)
        alb=1.d0
        el1=el-1.d0
        ivarf=iv(ic)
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
      end do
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
