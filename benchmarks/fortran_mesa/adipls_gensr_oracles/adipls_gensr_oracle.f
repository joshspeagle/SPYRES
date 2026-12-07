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
      use, intrinsic :: iso_fortran_env, only: compiler_version
      implicit double precision(a-h,o-z)
      character*64 sdkv
      dimension a(36),b(12),x(12),f(40),yv(40),xs(12),yi(24),zi(12)
      dimension yo(2),y(24),dy(24),d(12),e(12),yl(4,8),ylf(32),xl(8)
      dimension zq(12),zz3(12),scq(6)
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
      call get_environment_variable('MESASDK_VERSION_STR',sdkv)
      write(iout,'(a)') '# mesa_version: r26.4.1'
      write(iout,'(a)') '# compiler: '//trim(compiler_version())
      write(iout,'(a)') '# mesasdk_version: '//trim(sdkv)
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
        call orec(iout,'LI_X',z,1)
        call lir(z,zi,yo,yi,2,2,8,1,inter)
        call orec(iout,'LI_O',yo,2)
        yo(1)=inter
        call orec(iout,'LI_I',yo,1)
      end do
c lir1 (linear only, same saved n), mesh values equal to zero and to -0
c (lir.d.f:78, label 7, stores +0 over either), and a mesh of three points
      zr=0.d0
      yi(5)=0.d0
      yi(6)=-zr
      yi(7)=-zr
      call orec(iout,'LR_Y',yi,24)
      do ic=1,8
        nt=8
        l=2
        if(ic.eq.1) l=1
        z=0.05d0+0.27d0*(ic-1)
        if(ic.eq.3.or.ic.eq.5) z=zi(3)
        if(ic.eq.4.or.ic.eq.6) z=zi(4)
        if(ic.eq.7) nt=3
        if(ic.eq.7) z=0.31d0
        if(ic.eq.8) nt=3
        if(ic.eq.8) z=0.55d0
        yo(1)=-5.d0
        yo(2)=-6.d0
        if(ic.le.4.or.ic.eq.8) then
          call lir1(z,zi,yo,yi,2,2,nt,l,inter)
        else
          call lir(z,zi,yo,yi,2,2,nt,l,inter)
        end if
        scq(1)=z
        scq(2)=l
        scq(3)=nt
        scq(4)=inter
        scq(5)=ic
        call orec(iout,'LR_C',scq,5)
        call orec(iout,'LR_O',yo,2)
      end do
c lir error exit: zi(nt) = zi(1) returns inter = -1 after n has been
c reassigned (lir.d.f:63-65), and the saved n starts the next search
      do n=1,10
        zq(n)=0.2d0*(n-1)+0.03d0*sin(1.d0*n)
        zz3(n)=0.3d0
      end do
      call orec(iout,'LV_Z',zq,10)
      call orec(iout,'LV_ZZ',zz3,10)
      do ic=1,5
        l=1
        im=1
        z=zq(9)-0.01d0
        if(ic.eq.2) then
          im=2
          l=2
          z=0.31d0
        else if(ic.eq.3.or.ic.eq.5) then
          l=2
          z=zq(3)+0.01d0
        else if(ic.eq.4) then
          im=2
          z=0.31d0
        end if
        yo(1)=-5.d0
        yo(2)=-6.d0
        if(im.eq.1) then
          call lir(z,zq,yo,yi,2,2,10,l,inter)
        else
          call lir(z,zz3,yo,yi,2,2,10,l,inter)
        end if
        scq(1)=z
        scq(2)=l
        scq(3)=10
        scq(4)=inter
        scq(5)=im
        call orec(iout,'LV_C',scq,5)
        call orec(iout,'LV_O',yo,2)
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
c lir with -0 mesh values at four adjacent points: the linear path
c (lir.d.f:146, label 21) sums two -0 products and stores +0 over the -0;
c the cubic path (label 18) starts its sum at +0, so it gives +0 anyway
      do i=5,12
        yi(i)=-zr
      end do
      call orec(iout,'LZ_Y',yi,24)
      do ic=1,2
        z=0.5d0*(zi(4)+zi(5))
        yo(1)=-5.d0
        yo(2)=-6.d0
        if(ic.eq.1) then
          call lir1(z,zi,yo,yi,2,2,8,1,inter)
        else
          call lir(z,zi,yo,yi,2,2,8,1,inter)
        end if
        scq(1)=z
        scq(2)=1
        scq(3)=8
        scq(4)=inter
        scq(5)=ic
        call orec(iout,'LZ_C',scq,5)
        call orec(iout,'LZ_O',yo,2)
      end do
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
      call srdsw(iout)
      call srdsx(iout)
      call dltsw(iout)
      call dltsn(iout)
      call dltsq(iout,1)
      call dltsq(iout,2)
      call dirsw(iout)
      call rotksw(iout)
      call dirsy(iout)
      call setsw(iout)
      call rdfsw(iout)
      call rdmsw(iout)
      call nrisw(iout)
      call gmksw(iout)
      call uhxsw(iout)
      call bcsw(iout)
      call sphsw(iout)
      call nrksw(iout)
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
c  srdist family: log sites in rseta4 and resdsc (glibc vs crlibm)
      subroutine srdsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=12)
      dimension x(nn),aa(5,nn),data(8),xm(nn),rm(nn)
      dimension a5m(nn),a2m(nn),nsdisc(2,1)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdou=6
      istdpr=0
      xm(1)=0.10226035337308159d0
      xm(2)=0.20217852466389963d0
      xm(3)=0.2820755808282577d0
      xm(4)=0.35445672140016277d0
      xm(5)=0.4534856319529832d0
      xm(6)=0.5502083033898922d0
      xm(7)=0.6281148457519702d0
      xm(8)=0.6988565058197336d0
      xm(9)=0.7754338337531331d0
      xm(10)=0.8481486464185499d0
      xm(11)=0.942291436578517d0
      xm(12)=1.0d0
      rm(1)=1.2703345191696565d0
      rm(2)=1.013477003870691d0
      rm(3)=1.0213867400835175d0
      rm(4)=0.6227661141209031d0
      rm(5)=0.46034991978065215d0
      rm(6)=0.3210455500094871d0
      rm(7)=0.2269694149309574d0
      rm(8)=0.1874080890438327d0
      rm(9)=0.10626515218288621d0
      rm(10)=0.08872338492811624d0
      rm(11)=0.05648274518762791d0
      rm(12)=0.06154724580918762d0
      a5m(1)=1.1919917205353219d0
      a5m(2)=0.6462316955076565d0
      a5m(3)=1.2451040272384999d0
      a5m(4)=0.7377067370829148d0
      a5m(5)=0.9912565984988069d0
      a5m(6)=1.2593412639595258d0
      a5m(7)=0.7893499102604351d0
      a5m(8)=0.8837597410881071d0
      a5m(9)=0.6508060243055406d0
      a5m(10)=0.8563202416332071d0
      a5m(11)=0.6174519497480806d0
      a5m(12)=0.7674432102555456d0
      a2m(1)=0.2317927536235384d0
      a2m(2)=0.5824607809832507d0
      a2m(3)=0.44618277772433584d0
      a2m(4)=0.3395494945233766d0
      a2m(5)=0.40787578394089535d0
      a2m(6)=0.8874761272036442d0
      a2m(7)=0.44862629635553125d0
      a2m(8)=0.8126381766849471d0
      a2m(9)=0.25144609453142347d0
      a2m(10)=0.740509619485364d0
      a2m(11)=0.5765685477612663d0
      a2m(12)=0.26200223794091665d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call rseta4(x,aa,nn,data,5,10)
      call orec(iout,'SD_OA',aa,5*nn)
      xm(1)=0.07722754049211103d0
      xm(2)=0.14916339635211984d0
      xm(3)=0.2636386682491053d0
      xm(4)=0.3096289594023725d0
      xm(5)=0.37188272679611645d0
      xm(6)=0.4840660620060888d0
      xm(7)=0.5784214481876219d0
      xm(8)=0.6805982597433392d0
      xm(9)=0.7230222390829641d0
      xm(10)=0.8184143944342119d0
      xm(11)=0.8943093238717716d0
      xm(12)=1.0d0
      rm(1)=1.0161892944026245d0
      rm(2)=0.8648797196101883d0
      rm(3)=0.8055847521729289d0
      rm(4)=0.5621354412374299d0
      rm(5)=0.43369873080027094d0
      rm(6)=0.31215338309648416d0
      rm(7)=0.2255218951620116d0
      rm(8)=0.12609443581221688d0
      rm(9)=0.1699275930272364d0
      rm(10)=0.07822698966911516d0
      rm(11)=0.06604868624477316d0
      rm(12)=0.04026888372596926d0
      a5m(1)=0.8541266914519065d0
      a5m(2)=1.0343028768323244d0
      a5m(3)=0.892620406766684d0
      a5m(4)=1.1292961311633056d0
      a5m(5)=1.3315276670090153d0
      a5m(6)=1.3004105954834717d0
      a5m(7)=1.286101940567829d0
      a5m(8)=1.4434490712923496d0
      a5m(9)=0.8729797480462496d0
      a5m(10)=1.4351864537590506d0
      a5m(11)=1.2017684449327364d0
      a5m(12)=1.0613520471145574d0
      a2m(1)=1.143015991025263d0
      a2m(2)=0.9196462923838047d0
      a2m(3)=0.4711434832666334d0
      a2m(4)=0.8675544260881345d0
      a2m(5)=0.5868248860605496d0
      a2m(6)=0.8297524763268243d0
      a2m(7)=0.48424431424006725d0
      a2m(8)=1.1119289300720256d0
      a2m(9)=0.25993756209154123d0
      a2m(10)=0.9754165462907218d0
      a2m(11)=0.3469439461806239d0
      a2m(12)=0.4769668932747739d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,1)
      call orec(iout,'SD_OD1',aa,5*nn)
      xm(1)=0.042081299548660786d0
      xm(2)=0.1364803311512545d0
      xm(3)=0.1838724630981927d0
      xm(4)=0.2544422582331822d0
      xm(5)=0.3522673571912792d0
      xm(6)=0.40488797971595375d0
      xm(7)=0.4983494542475864d0
      xm(8)=0.6145663709612599d0
      xm(9)=0.6813733183480022d0
      xm(10)=0.7844380539161899d0
      xm(11)=0.9024820426309861d0
      xm(12)=1.0d0
      rm(1)=1.623515552718891d0
      rm(2)=0.9226633128667623d0
      rm(3)=0.8155958019776074d0
      rm(4)=0.4815907357445077d0
      rm(5)=0.34588246024735136d0
      rm(6)=0.24755223052528022d0
      rm(7)=0.24087761345768385d0
      rm(8)=0.2015370789128858d0
      rm(9)=0.11727356814799504d0
      rm(10)=0.08813334168335507d0
      rm(11)=0.06324674131743145d0
      rm(12)=0.06732960386535011d0
      a5m(1)=1.2600173523051583d0
      a5m(2)=1.4571698151337564d0
      a5m(3)=1.1589506917450088d0
      a5m(4)=0.6747886797990403d0
      a5m(5)=1.0203701679749553d0
      a5m(6)=0.999930869540977d0
      a5m(7)=1.1485002470560792d0
      a5m(8)=0.9528210857905969d0
      a5m(9)=0.8970533057893924d0
      a5m(10)=1.0433433235266318d0
      a5m(11)=1.0213256853649249d0
      a5m(12)=0.807906036690991d0
      a2m(1)=1.1815269157992967d0
      a2m(2)=0.8185429071643591d0
      a2m(3)=1.1036645933779596d0
      a2m(4)=0.7076295334157479d0
      a2m(5)=1.0714984436252464d0
      a2m(6)=0.4802237365623531d0
      a2m(7)=0.5015761663760825d0
      a2m(8)=1.1042544295590728d0
      a2m(9)=0.844721768513246d0
      a2m(10)=0.6955705771197964d0
      a2m(11)=1.1728460467918904d0
      a2m(12)=0.480435164099185d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,1)
      call orec(iout,'SD_OD1',aa,5*nn)
      xm(1)=0.051180826421342106d0
      xm(2)=0.10801243346171183d0
      xm(3)=0.1846517675149581d0
      xm(4)=0.23959421554115543d0
      xm(5)=0.33858435541228293d0
      xm(6)=0.40845368869002024d0
      xm(7)=0.4609576396142896d0
      xm(8)=0.5621646100093902d0
      xm(9)=0.6604318724422231d0
      xm(10)=0.7979621047775585d0
      xm(11)=0.9345803868281568d0
      xm(12)=1.0d0
      rm(1)=1.6276822876804073d0
      rm(2)=1.2094724104484467d0
      rm(3)=0.5674871146662491d0
      rm(4)=0.7325935862013954d0
      rm(5)=0.3927713072780152d0
      rm(6)=0.4130167247500491d0
      rm(7)=0.3042068126640233d0
      rm(8)=0.13593465246416872d0
      rm(9)=0.12564910258475767d0
      rm(10)=0.07498675017567367d0
      rm(11)=0.06341943212206849d0
      rm(12)=0.0544067305447833d0
      a5m(1)=0.7674376744100554d0
      a5m(2)=0.8251642489310961d0
      a5m(3)=0.6329144787454877d0
      a5m(4)=0.6131272929234932d0
      a5m(5)=1.4980863835607854d0
      a5m(6)=0.6189606773382327d0
      a5m(7)=1.4646761330928317d0
      a5m(8)=1.3733665356524294d0
      a5m(9)=0.9595916746064642d0
      a5m(10)=0.5734416419171776d0
      a5m(11)=0.5335708145641789d0
      a5m(12)=1.0818733555144495d0
      a2m(1)=1.0179626728525932d0
      a2m(2)=1.0789643166434237d0
      a2m(3)=0.7270217055986539d0
      a2m(4)=0.8962924043101428d0
      a2m(5)=1.1427113216506388d0
      a2m(6)=0.8501183135904549d0
      a2m(7)=1.0843543286966046d0
      a2m(8)=1.1981228204522267d0
      a2m(9)=0.5546393671277734d0
      a2m(10)=0.5103260089502515d0
      a2m(11)=0.6176907301375292d0
      a2m(12)=0.5337166015025867d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,1)
      call orec(iout,'SD_OD1',aa,5*nn)
      xm(1)=0.049585352113980664d0
      xm(2)=0.15735633227061752d0
      xm(3)=0.2286297751055268d0
      xm(4)=0.35047299348496164d0
      xm(5)=0.47747449276652326d0
      xm(6)=0.548987446979758d0
      xm(7)=0.6141541540175391d0
      xm(8)=0.7072790747260532d0
      xm(9)=0.762859707487034d0
      xm(10)=0.8330922282537664d0
      xm(11)=0.9327082913763677d0
      xm(12)=1.0d0
      rm(1)=1.1423435652016958d0
      rm(2)=0.8443618826383461d0
      rm(3)=0.6252548638973088d0
      rm(4)=0.6455419421055183d0
      rm(5)=0.5057762052554857d0
      rm(6)=0.30905682044030247d0
      rm(7)=0.2328413204461904d0
      rm(8)=0.12756451638414068d0
      rm(9)=0.1399980377007962d0
      rm(10)=0.11191786049811626d0
      rm(11)=0.08804980517625684d0
      rm(12)=0.03967607753628358d0
      a5m(1)=0.8551081570871211d0
      a5m(2)=0.6337528390714806d0
      a5m(3)=0.8754525839505176d0
      a5m(4)=0.6783584168189684d0
      a5m(5)=0.7623117561062591d0
      a5m(6)=1.1899716351357073d0
      a5m(7)=0.9364510173471846d0
      a5m(8)=0.8996134122469995d0
      a5m(9)=1.2417259986311109d0
      a5m(10)=1.0376447551401076d0
      a5m(11)=0.8702214647016959d0
      a5m(12)=0.7642602116323924d0
      a2m(1)=1.0807687913424908d0
      a2m(2)=0.9585504314899471d0
      a2m(3)=0.5794282449397266d0
      a2m(4)=0.9806649216248049d0
      a2m(5)=0.342804061507975d0
      a2m(6)=0.6146965143101104d0
      a2m(7)=0.40745139328405483d0
      a2m(8)=0.43189833995371657d0
      a2m(9)=0.5468162885354781d0
      a2m(10)=0.5463249320428096d0
      a2m(11)=0.4550229996416398d0
      a2m(12)=0.36669665752805175d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,1)
      call orec(iout,'SD_OD1',aa,5*nn)
      xm(1)=0.1212328487731131d0
      xm(2)=0.24289837030933387d0
      xm(3)=0.3362221938535703d0
      xm(4)=0.4191542655054081d0
      xm(5)=0.4886827643809358d0
      xm(6)=0.5963899658300097d0
      xm(7)=0.6568459725789983d0
      xm(8)=0.7085634133830319d0
      xm(9)=0.7528833327713137d0
      xm(10)=0.8211190518219365d0
      xm(11)=0.8758689298858755d0
      xm(12)=1.0d0
      rm(1)=1.0644165105131413d0
      rm(2)=1.202224267880173d0
      rm(3)=0.6796263982943452d0
      rm(4)=0.5513015000043966d0
      rm(5)=0.39813441093759405d0
      rm(6)=0.2564401314311171d0
      rm(7)=0.24307806047881006d0
      rm(8)=0.1581455418622342d0
      rm(9)=0.133337285649803d0
      rm(10)=0.08384538749647279d0
      rm(11)=0.06923876133135945d0
      rm(12)=0.04250436832867307d0
      a5m(1)=0.8465413585637577d0
      a5m(2)=0.9482842023531658d0
      a5m(3)=1.2834995664980986d0
      a5m(4)=0.667684520352608d0
      a5m(5)=1.014624335812098d0
      a5m(6)=1.1906247548885065d0
      a5m(7)=1.3153450281630004d0
      a5m(8)=1.4712119313459688d0
      a5m(9)=0.929636788892263d0
      a5m(10)=1.0901720797642334d0
      a5m(11)=0.6465362770576598d0
      a5m(12)=1.015396467344842d0
      a2m(1)=0.6312153213326772d0
      a2m(2)=1.0565285146355452d0
      a2m(3)=1.1070772755989782d0
      a2m(4)=0.4552439793860869d0
      a2m(5)=1.1337411357839255d0
      a2m(6)=0.9157220315934138d0
      a2m(7)=0.5693880895946075d0
      a2m(8)=0.7016285063731746d0
      a2m(9)=0.7547278909561981d0
      a2m(10)=0.4394329448413821d0
      a2m(11)=0.6904561392812658d0
      a2m(12)=0.5460900304636145d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,0)
      call orec(iout,'SD_OD0',aa,5*nn)
      xm(1)=0.09422321462807944d0
      xm(2)=0.20249448776573672d0
      xm(3)=0.32372915558708876d0
      xm(4)=0.40655501170062325d0
      xm(5)=0.4512857714778949d0
      xm(6)=0.5026458569447287d0
      xm(7)=0.6027817146349478d0
      xm(8)=0.6490657904775784d0
      xm(9)=0.7673917138903055d0
      xm(10)=0.8181077137414267d0
      xm(11)=0.8944120961829767d0
      xm(12)=1.0d0
      rm(1)=1.8406010364546472d0
      rm(2)=0.8117204375881396d0
      rm(3)=0.8204984011699861d0
      rm(4)=0.6654785948644694d0
      rm(5)=0.3561552637536666d0
      rm(6)=0.32062135125382124d0
      rm(7)=0.29869700231513563d0
      rm(8)=0.14302537993377198d0
      rm(9)=0.10369826904802884d0
      rm(10)=0.1254012306896565d0
      rm(11)=0.085056251900306d0
      rm(12)=0.06795740987170792d0
      a5m(1)=0.9664996462091696d0
      a5m(2)=1.4401097166628585d0
      a5m(3)=0.7470688648117949d0
      a5m(4)=1.155760525217313d0
      a5m(5)=0.9789131900362574d0
      a5m(6)=0.9937189818018991d0
      a5m(7)=1.2858503233954504d0
      a5m(8)=1.2804587813999397d0
      a5m(9)=1.007078388494302d0
      a5m(10)=1.0774362262082673d0
      a5m(11)=1.3530698644056334d0
      a5m(12)=0.6214489993546334d0
      a2m(1)=0.3320476030662733d0
      a2m(2)=0.8785050324239978d0
      a2m(3)=0.7664318676211641d0
      a2m(4)=0.870548559577905d0
      a2m(5)=0.6816509944138165d0
      a2m(6)=0.3977608215422432d0
      a2m(7)=0.6178092187398563d0
      a2m(8)=0.47826774706189995d0
      a2m(9)=0.6986787617065806d0
      a2m(10)=0.8721760320885896d0
      a2m(11)=0.590222612671544d0
      a2m(12)=0.5765562631147578d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,0)
      call orec(iout,'SD_OD0',aa,5*nn)
      xm(1)=0.08061453646526055d0
      xm(2)=0.20145374771988256d0
      xm(3)=0.25324765192961296d0
      xm(4)=0.3029649974213208d0
      xm(5)=0.399484239012832d0
      xm(6)=0.5192059327718831d0
      xm(7)=0.5663876789899873d0
      xm(8)=0.6196651315915463d0
      xm(9)=0.6878621319068203d0
      xm(10)=0.7560639870979572d0
      xm(11)=0.8814413586045308d0
      xm(12)=1.0d0
      rm(1)=1.7648697263585d0
      rm(2)=1.267689897698966d0
      rm(3)=0.8472183911871128d0
      rm(4)=0.5275604683307559d0
      rm(5)=0.5276359984050357d0
      rm(6)=0.2579405512928173d0
      rm(7)=0.2079009018690471d0
      rm(8)=0.2019105552391016d0
      rm(9)=0.12566962762613976d0
      rm(10)=0.09400318359167861d0
      rm(11)=0.05930496034211764d0
      rm(12)=0.06527127659771503d0
      a5m(1)=0.9311638472035231d0
      a5m(2)=1.2116341018427992d0
      a5m(3)=1.468105158964446d0
      a5m(4)=1.4650341980943242d0
      a5m(5)=0.6980200790453682d0
      a5m(6)=0.7163989984753727d0
      a5m(7)=1.3054913926660086d0
      a5m(8)=0.9409014970964574d0
      a5m(9)=0.8796302418195733d0
      a5m(10)=1.3205838881843275d0
      a5m(11)=0.9614628895793583d0
      a5m(12)=1.3964086437211924d0
      a2m(1)=1.1194224881459205d0
      a2m(2)=0.5185735424095448d0
      a2m(3)=0.8705994258445944d0
      a2m(4)=0.46211244464248763d0
      a2m(5)=0.6249740622631488d0
      a2m(6)=0.2201838899850171d0
      a2m(7)=0.2956790836478505d0
      a2m(8)=0.6232723544296614d0
      a2m(9)=0.6066672582312436d0
      a2m(10)=0.6563753835563662d0
      a2m(11)=0.6846533849255008d0
      a2m(12)=0.9693649867115379d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,0)
      call orec(iout,'SD_OD0',aa,5*nn)
      xm(1)=0.09325345850451784d0
      xm(2)=0.19966323358773017d0
      xm(3)=0.2950089134846143d0
      xm(4)=0.39345228366426577d0
      xm(5)=0.4967222926530695d0
      xm(6)=0.582808927904207d0
      xm(7)=0.6737554740922221d0
      xm(8)=0.7296775661277469d0
      xm(9)=0.8022070127515495d0
      xm(10)=0.8657550257564679d0
      xm(11)=0.9321039606195866d0
      xm(12)=1.0d0
      rm(1)=1.8243477724622097d0
      rm(2)=1.3986698065456984d0
      rm(3)=0.9678478430646479d0
      rm(4)=0.6360668154434419d0
      rm(5)=0.5362631603534899d0
      rm(6)=0.27369084962371865d0
      rm(7)=0.1890831363274773d0
      rm(8)=0.20189363872419241d0
      rm(9)=0.09225782395844724d0
      rm(10)=0.0882107543981812d0
      rm(11)=0.06112705380465741d0
      rm(12)=0.04424618500789633d0
      a5m(1)=0.9300413276424069d0
      a5m(2)=0.6383724974518354d0
      a5m(3)=1.1899657145900489d0
      a5m(4)=0.6358355320360102d0
      a5m(5)=0.6789714944894203d0
      a5m(6)=0.7148779226248912d0
      a5m(7)=0.7212696046518259d0
      a5m(8)=0.6766666496422029d0
      a5m(9)=0.9259403944266349d0
      a5m(10)=1.3275628777196489d0
      a5m(11)=1.3388960768542746d0
      a5m(12)=1.27773451374639d0
      a2m(1)=0.396512197962638d0
      a2m(2)=1.0046993808832565d0
      a2m(3)=1.139942877932536d0
      a2m(4)=0.3806011525362239d0
      a2m(5)=0.985859904050318d0
      a2m(6)=1.127033571873253d0
      a2m(7)=0.8291770499715176d0
      a2m(8)=0.49880178347123844d0
      a2m(9)=0.23508348642083127d0
      a2m(10)=1.0557964750759328d0
      a2m(11)=1.0874403198204037d0
      a2m(12)=0.5844788528128317d0
      do n=1,nn
        x(n)=xm(n)
        aa(1,n)=rm(n)
        aa(2,n)=a2m(n)
        aa(3,n)=1.d0
        aa(4,n)=0.3d0+0.01d0*dble(n)
        aa(5,n)=a5m(n)
      end do
      do n=1,8
        data(n)=0.d0
      end do
      nsdisc(1,1)=6
      nsdisc(2,1)=7
      call orec(iout,'SD_X',x,nn)
      call orec(iout,'SD_AA',aa,5*nn)
      call resdsc(x,aa,nn,data,nsdisc,1,5,0)
      call orec(iout,'SD_OD0',aa,5*nn)
      return
      end
c  srdist family: remaining happy-path rows (no libm sites; every row
c  read by exact bits)
      subroutine srmod(nh,x,aa,ma4)
      implicit double precision(a-h,o-z)
      dimension x(*),aa(5,*)
      do n=1,nh
        x(n)=0.02d0*dble(n-1)+0.0015d0*dble(n-1)**2
        aa(1,n)=1.2d0*exp(-2.5d0*x(n))
        aa(2,n)=0.4d0+1.3d0*x(n)
        aa(3,n)=1.6d0+0.1d0*x(n)
        if(ma4.eq.1) then
          aa(4,n)=1.d-6+6.d0*x(n)**3
        else if(ma4.eq.2) then
          aa(4,n)=0.5d0*(1.d0-x(n)/0.15d0)
        else if(ma4.eq.3) then
          aa(4,n)=-0.2d0-x(n)
        else
          aa(4,n)=0.3d0*x(n)*x(n)+0.01d0*dble(n)
        end if
        aa(5,n)=0.8d0+9.d0*x(n)*x(n)
      end do
      return
      end
      subroutine srdsx(iout)
      implicit double precision(a-h,o-z)
      parameter(nmx=40)
      dimension x(nmx),aa(5,nmx),xn(nmx),an(5,nmx),data(8),xsi(nmx)
      dimension ww(12,nmx),ninter(2,3),nnew(2,3),nsdisc(2,3),sc(8)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdou=6
      istdpr=0
      open(99,file='/dev/null')
      open(98,file='/dev/null')
c tstaml
      call srmod(12,x,aa,0)
      x(5)=0.d0
      x(9)=0.d0
      call orec(iout,'SX_TST_IN',x,12)
      call tstaml(x,aa,12,5)
      call orec(iout,'SX_TST_OUT',x,12)
c resexp, both expansions
      do ioldex=1,2
        call srmod(12,x,aa,0)
        data(1)=1.989d33
        data(2)=6.957d10
        data(3)=0.7d0
        data(4)=0.1d0
        data(5)=0.35d0
        data(6)=0.12d0
        data(7)=0.d0
        data(8)=0.d0
        do n=1,14
          xn(n)=0.0013d0*dble(n)**2
          do i=1,5
            an(i,n)=dble(i)*0.5d0+dble(n)
          end do
        end do
        an(5,13)=4.2d0
        an(5,14)=3.d0
        call orec(iout,'SX_RX_X',x,12)
        call orec(iout,'SX_RX_AA',aa,60)
        call orec(iout,'SX_RX_XN',xn,14)
        call orec(iout,'SX_RX_DAT',data,8)
        call resexp(x,aa,12,5,xn,an,14,5,data,3-ioldex)
        call orec(iout,'SX_RX_OUT',an,70)
      end do
c stcvzb: insertion, too close (no point), no edge
      do icase=1,6
        nn=12
        if(icase.eq.1) call srmod(nn,x,aa,2)
        if(icase.eq.2) then
          call srmod(nn,x,aa,2)
          do n=1,nn
            aa(4,n)=1.d-3*dble(nn-n)
          end do
          aa(4,8)=5.d-4
          aa(4,9)=-1.d-3
          aa(4,7)=6.d-4
        end if
        if(icase.eq.3) call srmod(nn,x,aa,3)
c  a4(n) exactly the single-precision 1.e-4 (stcvzb: 1.e-4 literal)
        if(icase.eq.4) then
          call srmod(nn,x,aa,2)
          do n=1,nn
            aa(4,n)=-1.d-3
          end do
          do n=1,6
            aa(4,n)=0.01d0
          end do
          aa(4,7)=1.5d-4
          aa(4,8)=9.999999747378752d-5
        end if
c  xcb between the double and single-precision 0.99*x(ncb1)+0.01*x(ncb)
        if(icase.ge.5) then
          call srmod(nn,x,aa,2)
          do n=1,nn
            aa(4,n)=-1.d-3
          end do
          do n=1,5
            aa(4,n)=0.01d0
          end do
          aa(4,6)=2.d-3
          aa(4,7)=1.5d-4
          x(8)=0.17698935298913096d0
          if(icase.eq.6) x(8)=0.17698935128444834d0
        end if
        call orec(iout,'SX_CV_X',x,12)
        call orec(iout,'SX_CV_AA',aa,60)
        call stcvzb(x,aa,data,nn,5,ncb1)
        sc(1)=nn
        sc(2)=ncb1
        call orec(iout,'SX_CV_SC',sc,2)
        call orec(iout,'SX_CV_XO',x,nn)
        call orec(iout,'SX_CV_AO',aa,5*nn)
      end do
c testcg: cg reset, cg unchanged
      call srmod(12,x,aa,0)
      call orec(iout,'SX_CG_X',x,12)
      call orec(iout,'SX_CG_AA',aa,60)
      do icase=1,2
        cg=1.d6
        if(icase.eq.2) cg=1.d-3
        call testcg(x,aa,5,12,0.4d0,cg)
        call orec(iout,'SX_CG_OUT',cg,1)
      end do
c resdsc: x(n)-x(n-1) between the single and double 1.e-5*x(n)
      call srmod(12,x,aa,0)
      x(4)=0.10399896000001041d0
      x(9)=0.21350213499997867d0
      call orec(iout,'SX_DS_X',x,12)
      call orec(iout,'SX_DS_AA',aa,60)
      do nd=1,0,-1
        call srmod(12,xn,an,0)
        do n=1,12
          do i=1,5
            an(i,n)=aa(i,n)
          end do
        end do
        nsdisc(1,1)=6
        nsdisc(2,1)=7
        call resdsc(x,an,12,data,nsdisc,1,5,nd)
        if(nd.eq.1) call orec(iout,'SX_DS_O1',an,60)
        if(nd.eq.0) call orec(iout,'SX_DS_O0',an,60)
      end do
c cont_ccore: adda4 = 0, no convective core, convective core
      do icase=1,3
        call srmod(12,x,aa,1)
        adda4=0.d0
        if(icase.ge.2) adda4=0.8d0
        if(icase.eq.2) aa(4,2)=1.d0
        call orec(iout,'SX_CC_X',x,12)
        call orec(iout,'SX_CC_AA',aa,60)
        hcore=-9.d0
        nxc=-9
        call cont_ccore(adda4,2.5d0,x,aa,12,5,hcore,nxc)
        sc(1)=hcore
        sc(2)=nxc
        call orec(iout,'SX_CC_OUT',sc,2)
      end do
c test_mono: monotonic, one dip, dip that never recovers, dip at n = 3
c (reads xsi1(2), never written: static zero, srdist.c.d.f:1994, #1371)
      do icase=1,4
        nh=12
        call srmod(nh,x,aa,0)
        do n=1,nh
          xsi(n)=3.d0*x(n)+x(n)**2
          xn(n)=3.d0+2.d0*x(n)
        end do
        if(icase.ge.2) then
          xsi(6)=xsi(4)-0.01d0
          xsi(7)=xsi(5)-0.02d0
        end if
        if(icase.eq.3) then
          do n=8,nh
            xsi(n)=xsi(5)-0.03d0
          end do
        end if
        if(icase.eq.4) xsi(3)=xsi(2)-0.02d0
        call orec(iout,'SX_TM_X',x,12)
        call orec(iout,'SX_TM_XN',xn,12)
        call orec(iout,'SX_TM_IN',xsi,12)
        call test_mono(x,xn,xsi,nh)
        call orec(iout,'SX_TM_OUT',xsi,12)
      end do
c cont_rcore: icase 1 adds points; icase 2 resets xsi (n1 .gt. 2 and
c n1 = 2, with a discontinuity limit), early return on xsi1 .ge. xsilim
      do ic=1,6
        nh=12
        call srmod(nh,x,aa,4)
        do n=1,nh
          xsi(n)=2.5d0*x(n)+9.d0*x(n)**2
        end do
        do n=nh+1,nmx
          x(n)=0.d0
          xsi(n)=0.d0
          do i=1,5
            aa(i,n)=0.d0
          end do
        end do
        ninter(1,1)=1
        ninter(2,1)=9
        nnew(1,1)=1
        nnew(2,1)=1
        icase=2
        kdisc=0
        sig1=0.5d0
        if(ic.eq.1) then
          icase=1
          sig1=0.02d0
        else if(ic.eq.2) then
          icase=1
          sig1=0.25d0
        else if(ic.eq.3) then
          sig1=0.25d0
        else if(ic.eq.4) then
          sig1=0.02d0
        else if(ic.eq.5) then
          kdisc=1
          sig1=0.25d0
        else
          sig1=0.25d0
          do n=1,nh
            xsi(n)=150.d0*x(n)
          end do
        end if
        call orec(iout,'SX_RC_X',x,12)
        call orec(iout,'SX_RC_AA',aa,60)
        call orec(iout,'SX_RC_XSI',xsi,12)
        ix=3
        call cont_rcore(x,aa,nh,5,ix,sig1,xsi,ninter,nnew,kdisc,icase)
        sc(1)=nh
        call orec(iout,'SX_RC_NH',sc,1)
        call orec(iout,'SX_RC_XO',x,nh)
        call orec(iout,'SX_RC_AO',aa,5*nh)
        call orec(iout,'SX_RC_XSIO',xsi,nh)
      end do
c rescale_mesh: no discontinuity and with one
      istdpr=98
c  nout must be positive: upstream evaluates mod(n-1,nd) with nd = 0
c  otherwise (no short-circuit), which traps
      do icase=1,2
        nh=12
        call srmod(nh,x,aa,0)
        do n=1,nh
          do i=1,12
            ww(i,n)=0.d0
          end do
          ww(2,n)=0.3d0+x(n)
          ww(4,n)=1.d0+2.d0*x(n)**2+0.5d0*sin(9.d0*x(n))
          ww(5,n)=0.1d0+x(n)
        end do
        kdisc=0
        if(icase.eq.2) then
          kdisc=1
          nsdisc(1,1)=6
          nsdisc(2,1)=7
        end if
        call orec(iout,'SX_RM_X',x,12)
        call orec(iout,'SX_RM_WW',ww,144)
        call rescale_mesh(x,ww,nh,1.d0,0.3d0,0.2d0,0.4d0,12,xn,kdisc,
     *    nsdisc,4,1,0)
        call orec(iout,'SX_RM_WO',ww,144)
        call orec(iout,'SX_RM_XN',xn,12)
      end do
      return
      end
c  delta1/2/3: squares and cubes that glibc pow rounds differently
c  from x*x (and 4./3. single fold); inputs placed on such values
      subroutine dltsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=40)
      dimension x(nn),y(2,nn),aa(5,nn),om(nn),omc(nn),u(2,nn)
      dimension xis(2,nn),d1(nn),d1as(nn),d2(nn),d2as(nn)
      dimension d3(20001),d3as(20001),sc(8)
      common/csumma/ cs(50)
      common/crot_split/ beta, split(1)
      common/cstdio/ istdin, istdou, istdpr, istder
      open(98,file='/dev/null')
      istdpr=98
      istder=98
      do j=1,50
        cs(j)=0.d0
      end do
      cs(2)=1.989d33
      cs(3)=6.96d10
      cs(20)=2.2d0
      beta=0.7d0
      el=2.d0
      x(1)=0.02d0
      y(1,1)=0.5285618433218591d0
      y(2,1)=0.562909777946442d0
      aa(1,1)=1.1529473269827877d0
      aa(2,1)=0.42000000000000004d0
      aa(3,1)=1.602d0
      aa(4,1)=0.01008d0
      aa(5,1)=0.8012d0
      om(1)=0.002012d0
      omc(1)=2.d-3
      u(1,1)=0.5506458381626738d0
      u(2,1)=0.5473680055179261d0
      xis(1,1)=0.17300938948152633d0
      xis(2,1)=0.1321239275679915d0
      x(2)=0.044d0
      y(1,2)=0.9341754588565747d0
      y(2,2)=0.6173943268507217d0
      aa(1,2)=1.0989130520679906d0
      aa(2,2)=0.444d0
      aa(3,2)=1.6044d0
      aa(4,2)=0.010387200000000001d0
      aa(5,2)=0.8058080000000001d0
      om(2)=0.0020264000000000002d0
      omc(2)=2.d-3
      u(1,2)=0.7882758064553275d0
      u(2,2)=0.5348805338416267d0
      xis(1,2)=0.2272664344714237d0
      xis(2,2)=0.1325669243115457d0
      x(3)=0.068d0
      y(1,3)=0.4964591723477456d0
      y(2,3)=0.5605071892799955d0
      aa(1,3)=1.0474111589864632d0
      aa(2,3)=0.468d0
      aa(3,3)=1.6068d0
      aa(4,3)=0.0109248d0
      aa(5,3)=0.813872d0
      om(3)=0.0020408d0
      omc(3)=2.d-3
      u(1,3)=0.8942225593900605d0
      u(2,3)=0.42235982073691647d0
      xis(1,3)=0.21038519586403656d0
      xis(2,3)=0.16351497377389945d0
      x(4)=0.09200000000000001d0
      y(1,4)=1.160440777622325d0
      y(2,4)=0.40248121778715773d0
      aa(1,4)=0.9983229645920061d0
      aa(2,4)=0.49200000000000005d0
      aa(3,4)=1.6092000000000002d0
      aa(4,4)=0.011692800000000001d0
      aa(5,4)=0.825392d0
      om(4)=0.0020552d0
      omc(4)=2.d-3
      u(1,4)=0.7370054996147799d0
      u(2,4)=0.496358675063718d0
      xis(1,4)=0.1347176502988698d0
      xis(2,4)=0.17065162680613755d0
      x(5)=0.116d0
      y(1,5)=0.3995254764417528d0
      y(2,5)=0.3619788504354773d0
      aa(1,5)=0.9515353479680204d0
      aa(2,5)=0.516d0
      aa(3,5)=1.6116000000000001d0
      aa(4,5)=0.0126912d0
      aa(5,5)=0.840368d0
      om(5)=0.0020696d0
      omc(5)=2.d-3
      u(1,5)=0.8267162507002752d0
      u(2,5)=0.38660023701228424d0
      xis(1,5)=0.10982707307638098d0
      xis(2,5)=0.20324928804978615d0
      x(6)=0.13999999999999999d0
      y(1,6)=1.09922451989129d0
      y(2,6)=0.3874908361806708d0
      aa(1,6)=0.9069404897468705d0
      aa(2,6)=0.54d0
      aa(3,6)=1.614d0
      aa(4,6)=0.013919999999999998d0
      aa(5,6)=0.8588d0
      om(6)=0.002084d0
      omc(6)=2.d-3
      u(1,6)=0.5269205936316534d0
      u(2,6)=0.58341809691477d0
      xis(1,6)=0.298248701522441d0
      xis(2,6)=0.24993075861175845d0
      x(7)=0.164d0
      y(1,7)=1.1533041948655172d0
      y(2,7)=0.3537366151302913d0
      aa(1,7)=0.8644356236463616d0
      aa(2,7)=0.5640000000000001d0
      aa(3,7)=1.6164d0
      aa(4,7)=0.0153792d0
      aa(5,7)=0.880688d0
      om(7)=0.0020984d0
      omc(7)=2.d-3
      u(1,7)=0.7885506076038775d0
      u(2,7)=0.5599736727053949d0
      xis(1,7)=0.16989110703284116d0
      xis(2,7)=0.18468239726454605d0
      x(8)=0.188d0
      y(1,8)=0.6304162947710552d0
      y(2,8)=0.7196443612771957d0
      aa(1,8)=0.8239227996507612d0
      aa(2,8)=0.5880000000000001d0
      aa(3,8)=1.6188d0
      aa(4,8)=0.017068800000000002d0
      aa(5,8)=0.9060320000000001d0
      om(8)=0.0021128d0
      omc(8)=2.d-3
      u(1,8)=0.8561467074641806d0
      u(2,8)=0.41143657204211553d0
      xis(1,8)=0.1694313853535851d0
      xis(2,8)=0.2617138518973463d0
      x(9)=0.212d0
      y(1,9)=0.39187706347206447d0
      y(2,9)=0.5323343217479068d0
      aa(1,9)=0.7853086582906302d0
      aa(2,9)=0.612d0
      aa(3,9)=1.6212000000000002d0
      aa(4,9)=0.0189888d0
      aa(5,9)=0.9348320000000001d0
      om(9)=0.0021272d0
      omc(9)=2.d-3
      u(1,9)=0.7489015000619792d0
      u(2,9)=0.4897535412236015d0
      xis(1,9)=0.24176871572934713d0
      xis(2,9)=0.24527407090897746d0
      x(10)=0.236d0
      y(1,10)=0.7476813197343479d0
      y(2,10)=0.2950309724391238d0
      aa(1,10)=0.7485042155013025d0
      aa(2,10)=0.636d0
      aa(3,10)=1.6236000000000002d0
      aa(4,10)=0.021139199999999997d0
      aa(5,10)=0.9670880000000001d0
      om(10)=0.0021416d0
      omc(10)=2.d-3
      u(1,10)=0.7074558594065248d0
      u(2,10)=0.5244306804928152d0
      xis(1,10)=0.19735540004816754d0
      xis(2,10)=0.25477996326144936d0
      x(11)=0.26140106038663924d0
      y(1,11)=1.0175531124096275d0
      y(2,11)=0.46660638310639d0
      aa(1,11)=0.711428353759512d0
      aa(2,11)=0.6614010603866393d0
      aa(3,11)=1.626140106038664d0
      aa(4,11)=0.023666102874251884d0
      aa(5,11)=1.0049915431137784d0
      om(11)=0.0021568406362319835d0
      omc(11)=2.d-3
      u(1,11)=0.8733517988326138d0
      u(2,11)=0.5875630651265431d0
      xis(1,11)=0.10227478191795399d0
      xis(2,11)=0.13340656779685975d0
      x(12)=0.28400000000000003d0
      y(1,12)=1.1527131790957261d0
      y(2,12)=0.2553440418422621d0
      aa(1,12)=0.6799891456586695d0
      aa(2,12)=0.684d0
      aa(3,12)=1.6284d0
      aa(4,12)=0.026131200000000007d0
      aa(5,12)=1.041968d0
      om(12)=0.0021704d0
      omc(12)=2.d-3
      u(1,12)=0.6097074966378798d0
      u(2,12)=0.44230913592271937d0
      xis(1,12)=0.23223286078024502d0
      xis(2,12)=0.12579618397699585d0
      x(13)=0.30800000000000005d0
      y(1,13)=1.066779539462023d0
      y(2,13)=0.42596908198464084d0
      aa(1,13)=0.6481206295732446d0
      aa(2,13)=0.7080000000000001d0
      aa(3,13)=1.6308d0
      aa(4,13)=0.028972800000000007d0
      aa(5,13)=1.0845920000000002d0
      om(13)=0.0021848d0
      omc(13)=2.d-3
      u(1,13)=0.8027387663300463d0
      u(2,13)=0.4339786514285786d0
      xis(1,13)=0.23413090288275706d0
      xis(2,13)=0.2451122090110019d0
      x(14)=0.332d0
      y(1,14)=1.0204548128261284d0
      y(2,14)=0.4466693091031737d0
      aa(1,14)=0.6177456701482034d0
      aa(2,14)=0.732d0
      aa(3,14)=1.6332d0
      aa(4,14)=0.0320448d0
      aa(5,14)=1.1306720000000001d0
      om(14)=0.0021991999999999997d0
      omc(14)=2.d-3
      u(1,14)=0.8167720886711993d0
      u(2,14)=0.3483253586130403d0
      xis(1,14)=0.2937762640232389d0
      xis(2,14)=0.2601961692528478d0
      x(15)=0.35600000000000004d0
      y(1,15)=1.0734648526580077d0
      y(2,15)=0.2907935599319087d0
      aa(1,15)=0.588794270039088d0
      aa(2,15)=0.756d0
      aa(3,15)=1.6356000000000002d0
      aa(4,15)=0.03534720000000001d0
      aa(5,15)=1.1802080000000001d0
      om(15)=0.0022136d0
      omc(15)=2.d-3
      u(1,15)=0.6038815622175709d0
      u(2,15)=0.5820742121769666d0
      xis(1,15)=0.17843078938204787d0
      xis(2,15)=0.1539498575754938d0
      x(16)=0.38d0
      y(1,16)=0.4282156859470557d0
      y(2,16)=0.2849536524710812d0
      aa(1,16)=0.561199712411891d0
      aa(2,16)=0.78d0
      aa(3,16)=1.6380000000000001d0
      aa(4,16)=0.038880000000000005d0
      aa(5,16)=1.2332d0
      om(16)=0.002228d0
      omc(16)=2.d-3
      u(1,16)=0.5469065973933778d0
      u(2,16)=0.3467016056668707d0
      xis(1,16)=0.252602136518124d0
      xis(2,16)=0.1252961736490279d0
      x(17)=0.404d0
      y(1,17)=0.30581694840471296d0
      y(2,17)=0.2940443974365047d0
      aa(1,17)=0.5348984071979522d0
      aa(2,17)=0.804d0
      aa(3,17)=1.6404d0
      aa(4,17)=0.042643200000000006d0
      aa(5,17)=1.2896480000000001d0
      om(17)=0.0022424d0
      omc(17)=2.d-3
      u(1,17)=0.658666037748001d0
      u(2,17)=0.4900703748767528d0
      xis(1,17)=0.19082590176767955d0
      xis(2,17)=0.11746683350475284d0
      x(18)=0.42800000000000005d0
      y(1,18)=0.6727079454043772d0
      y(2,18)=0.5422455666698903d0
      aa(1,18)=0.5098297445543094d0
      aa(2,18)=0.8280000000000001d0
      aa(3,18)=1.6428d0
      aa(4,18)=0.04663680000000001d0
      aa(5,18)=1.349552d0
      om(18)=0.0022568d0
      omc(18)=2.d-3
      u(1,18)=0.8302552018173665d0
      u(2,18)=0.48638125849637914d0
      xis(1,18)=0.2647525638169483d0
      xis(2,18)=0.19455313792962034d0
      x(19)=0.452d0
      y(1,19)=0.5012677557166044d0
      y(2,19)=0.582627966395822d0
      aa(1,19)=0.4859359551918058d0
      aa(2,19)=0.8520000000000001d0
      aa(3,19)=1.6452d0
      aa(4,19)=0.050860800000000005d0
      aa(5,19)=1.412912d0
      om(19)=0.0022712d0
      omc(19)=2.d-3
      u(1,19)=0.687455548547409d0
      u(2,19)=0.5215836377254681d0
      xis(1,19)=0.15244371175335883d0
      xis(2,19)=0.20400844920479388d0
      x(20)=0.47600000000000003d0
      y(1,20)=0.4949393153559116d0
      y(2,20)=0.4322948525354771d0
      aa(1,20)=0.46316197724909053d0
      aa(2,20)=0.8760000000000001d0
      aa(3,20)=1.6476000000000002d0
      aa(4,20)=0.05531520000000001d0
      aa(5,20)=1.4797280000000002d0
      om(20)=0.0022856d0
      omc(20)=2.d-3
      u(1,20)=0.5105624447506112d0
      u(2,20)=0.5683970004186569d0
      xis(1,20)=0.14503934289183662d0
      xis(2,20)=0.15672398704415416d0
      x(21)=0.5d0
      y(1,21)=0.8568221126110893d0
      y(2,21)=0.47526483349992155d0
      aa(1,21)=0.4414553294057308d0
      aa(2,21)=0.9d0
      aa(3,21)=1.6500000000000001d0
      aa(4,21)=0.060000000000000005d0
      aa(5,21)=1.55d0
      om(21)=0.0023d0
      omc(21)=2.d-3
      u(1,21)=0.5471513979520453d0
      u(2,21)=0.5410076768257688d0
      xis(1,21)=0.15492149659972368d0
      xis(2,21)=0.11511189489407568d0
      x(22)=0.524d0
      y(1,22)=1.1025168690927256d0
      y(2,22)=0.788880474306948d0
      aa(1,22)=0.4207659899420315d0
      aa(2,22)=0.924d0
      aa(3,22)=1.6524d0
      aa(4,22)=0.0649152d0
      aa(5,22)=1.623728d0
      om(22)=0.0023144d0
      omc(22)=2.d-3
      u(1,22)=0.8168503987828587d0
      u(2,22)=0.5424783667102324d0
      xis(1,22)=0.2579705738436988d0
      xis(2,22)=0.24997180513392517d0
      x(23)=0.548d0
      y(1,23)=0.9921406026796018d0
      y(2,23)=0.5726095046726429d0
      aa(1,23)=0.4010462814668637d0
      aa(2,23)=0.9480000000000001d0
      aa(3,23)=1.6548d0
      aa(4,23)=0.0700608d0
      aa(5,23)=1.7009120000000002d0
      om(23)=0.0023288000000000002d0
      omc(23)=2.d-3
      u(1,23)=0.6896587686797537d0
      u(2,23)=0.38049196377996947d0
      xis(1,23)=0.2127255533669307d0
      xis(2,23)=0.12122219039034171d0
      x(24)=0.5720000000000001d0
      y(1,24)=1.0129916481856647d0
      y(2,24)=0.5569438665506721d0
      aa(1,24)=0.3822507610478627d0
      aa(2,24)=0.9720000000000001d0
      aa(3,24)=1.6572d0
      aa(4,24)=0.07543680000000001d0
      aa(5,24)=1.7815520000000002d0
      om(24)=0.0023432d0
      omc(24)=2.d-3
      u(1,24)=0.8004187760816455d0
      u(2,24)=0.5418188339540873d0
      xis(1,24)=0.2619295512850238d0
      xis(2,24)=0.15532533115973474d0
      x(25)=0.5960000000000001d0
      y(1,25)=0.8027376746829122d0
      y(2,25)=0.48914022709426064d0
      aa(1,25)=0.36433611549080774d0
      aa(2,25)=0.9960000000000001d0
      aa(3,25)=1.6596000000000002d0
      aa(4,25)=0.08104320000000002d0
      aa(5,25)=1.8656480000000004d0
      om(25)=0.0023576d0
      omc(25)=2.d-3
      u(1,25)=0.5933124189097023d0
      u(2,25)=0.34881865936892886d0
      xis(1,25)=0.20562565592230955d0
      xis(2,25)=0.28808766795012625d0
      x(26)=0.62d0
      y(1,26)=0.34331309614001054d0
      y(2,26)=0.5685252524771387d0
      aa(1,26)=0.3472610615268607d0
      aa(2,26)=1.02d0
      aa(3,26)=1.6620000000000001d0
      aa(4,26)=0.08688d0
      aa(5,26)=1.9532d0
      om(26)=0.002372d0
      omc(26)=2.d-3
      u(1,26)=0.5538586684195939d0
      u(2,26)=0.49108774407663036d0
      xis(1,26)=0.13175163108260918d0
      xis(2,26)=0.11628177687792898d0
      x(27)=0.644d0
      y(1,27)=0.3938175680743133d0
      y(2,27)=0.4933889797245423d0
      aa(1,27)=0.3309862506776512d0
      aa(2,27)=1.044d0
      aa(3,27)=1.6644d0
      aa(4,27)=0.0929472d0
      aa(5,27)=2.0442080000000002d0
      om(27)=0.0023864000000000003d0
      omc(27)=2.d-3
      u(1,27)=0.7109941698108075d0
      u(2,27)=0.41061385218428226d0
      xis(1,27)=0.2657320959638769d0
      xis(2,27)=0.22334219668827862d0
      x(28)=0.668d0
      y(1,28)=0.38427325491972364d0
      y(2,28)=0.764756847563884d0
      aa(1,28)=0.315474178578974d0
      aa(2,28)=1.068d0
      aa(3,28)=1.6668d0
      aa(4,28)=0.09924480000000002d0
      aa(5,28)=2.138672d0
      om(28)=0.0024008d0
      omc(28)=2.d-3
      u(1,28)=0.8387384033124665d0
      u(2,28)=0.516699951608042d0
      xis(1,28)=0.13173759522746223d0
      xis(2,28)=0.20606639184960351d0
      x(29)=0.6920000000000001d0
      y(1,29)=0.7582369760346998d0
      y(2,29)=0.42408648511294733d0
      aa(1,29)=0.3006890985541425d0
      aa(2,29)=1.092d0
      aa(3,29)=1.6692d0
      aa(4,29)=0.10577280000000001d0
      aa(5,29)=2.236592d0
      om(29)=0.0024152d0
      omc(29)=2.d-3
      u(1,29)=0.5243313034200585d0
      u(2,29)=0.5973628981455366d0
      xis(1,29)=0.13232963080066804d0
      xis(2,29)=0.15570250678808306d0
      x(30)=0.7160000000000001d0
      y(1,30)=1.0629627882686319d0
      y(2,30)=0.2832145953278621d0
      aa(1,30)=0.28659693923783086d0
      aa(2,30)=1.116d0
      aa(3,30)=1.6716000000000002d0
      aa(4,30)=0.11253120000000003d0
      aa(5,30)=2.337968d0
      om(30)=0.0024296d0
      omc(30)=2.d-3
      u(1,30)=0.7333822379560562d0
      u(2,30)=0.32043600402083355d0
      xis(1,30)=0.13382255809320814d0
      xis(2,30)=0.2492416966278873d0
      x(31)=0.74d0
      y(1,31)=0.9532622761555531d0
      y(2,31)=0.7130580542283327d0
      aa(1,31)=0.27316522606057525d0
      aa(2,31)=1.1400000000000001d0
      aa(3,31)=1.6740000000000002d0
      aa(4,31)=0.11951999999999999d0
      aa(5,31)=2.4428d0
      om(31)=0.002444d0
      omc(31)=2.d-3
      u(1,31)=0.8817326277385861d0
      u(2,31)=0.5194981064968872d0
      xis(1,31)=0.1972670770584203d0
      xis(2,31)=0.10741922730583453d0
      x(32)=0.764d0
      y(1,32)=1.1745364734951718d0
      y(2,32)=0.3081263842118672d0
      aa(1,32)=0.2603630064129988d0
      aa(2,32)=1.1640000000000001d0
      aa(3,32)=1.6764000000000001d0
      aa(4,32)=0.12673920000000002d0
      aa(5,32)=2.551088d0
      om(32)=0.0024584000000000003d0
      omc(32)=2.d-3
      u(1,32)=0.5400076093842922d0
      u(2,32)=0.5644275210662609d0
      xis(1,32)=0.10338905529016834d0
      xis(2,32)=0.12840804854208315d0
      x(33)=0.788d0
      y(1,33)=0.6130108062398829d0
      y(2,33)=0.2253605560345668d0
      aa(1,33)=0.24816077831730618d0
      aa(2,33)=1.1880000000000002d0
      aa(3,33)=1.6788d0
      aa(4,33)=0.13418880000000002d0
      aa(5,33)=2.662832d0
      om(33)=0.0024728d0
      omc(33)=2.d-3
      u(1,33)=0.5589036227894073d0
      u(2,33)=0.3597624998783815d0
      xis(1,33)=0.24503734431590407d0
      xis(2,33)=0.2601017495804179d0
      x(34)=0.812d0
      y(1,34)=0.4012072230944066d0
      y(2,34)=0.6083579660524083d0
      aa(1,34)=0.23653042244167516d0
      aa(2,34)=1.2120000000000002d0
      aa(3,34)=1.6812d0
      aa(4,34)=0.14186880000000004d0
      aa(5,34)=2.778032d0
      om(34)=0.0024872d0
      omc(34)=2.d-3
      u(1,34)=0.6012473352319663d0
      u(2,34)=0.4032061640313247d0
      xis(1,34)=0.13485694071576182d0
      xis(2,34)=0.1799852681523882d0
      x(35)=0.8360000000000001d0
      y(1,35)=0.3948080341295834d0
      y(2,35)=0.5385269519460548d0
      aa(1,35)=0.22544513730087584d0
      aa(2,35)=1.2360000000000002d0
      aa(3,35)=1.6836000000000002d0
      aa(4,35)=0.14977920000000003d0
      aa(5,35)=2.896688d0
      om(35)=0.0025016d0
      omc(35)=2.d-3
      u(1,35)=0.6314448770672743d0
      u(2,35)=0.3625298426033593d0
      xis(1,35)=0.19047714005065572d0
      xis(2,35)=0.18874581552090763d0
      x(36)=0.86d0
      y(1,36)=0.8666003820747528d0
      y(2,36)=0.6414437039555791d0
      aa(1,36)=0.21487937749379185d0
      aa(2,36)=1.26d0
      aa(3,36)=1.6860000000000002d0
      aa(4,36)=0.15792d0
      aa(5,36)=3.0187999999999997d0
      om(36)=0.002516d0
      omc(36)=2.d-3
      u(1,36)=0.6408447366542451d0
      u(2,36)=0.5902789600566924d0
      xis(1,36)=0.14540092045953978d0
      xis(2,36)=0.23306246742963677d0
      x(37)=0.884d0
      y(1,37)=0.9343980713046807d0
      y(2,37)=0.7810803433777274d0
      aa(1,37)=0.2048087948355146d0
      aa(2,37)=1.284d0
      aa(3,37)=1.6884000000000001d0
      aa(4,37)=0.16629120000000003d0
      aa(5,37)=3.144368d0
      om(37)=0.0025304000000000004d0
      omc(37)=2.d-3
      u(1,37)=0.815817146175148d0
      u(2,37)=0.4913474071754542d0
      xis(1,37)=0.16804969156138283d0
      xis(2,37)=0.12314895402792321d0
      x(38)=0.908d0
      y(1,38)=0.8364024560930481d0
      y(2,38)=0.48109745274229887d0
      aa(1,38)=0.19521018224835368d0
      aa(2,38)=1.308d0
      aa(3,38)=1.6908d0
      aa(4,38)=0.17489280000000001d0
      aa(5,38)=3.2733920000000003d0
      om(38)=0.0025448d0
      omc(38)=2.d-3
      u(1,38)=0.7323480347157835d0
      u(2,38)=0.34701297019581595d0
      xis(1,38)=0.2573713532163078d0
      xis(2,38)=0.2678198195529401d0
      x(39)=0.932d0
      y(1,39)=0.9522947215026045d0
      y(2,39)=0.645365791580072d0
      aa(1,39)=0.18606142028246322d0
      aa(2,39)=1.332d0
      aa(3,39)=1.6932d0
      aa(4,39)=0.18372480000000002d0
      aa(5,39)=3.4058720000000005d0
      om(39)=0.0025592d0
      omc(39)=2.d-3
      u(1,39)=0.5931558202830384d0
      u(2,39)=0.5157835483073198d0
      xis(1,39)=0.1389058264154831d0
      xis(2,39)=0.28781372144071715d0
      x(40)=0.9560000000000001d0
      y(1,40)=0.9178938673293147d0
      y(2,40)=0.264510306144965d0
      aa(1,40)=0.17734142614284343d0
      aa(2,40)=1.356d0
      aa(3,40)=1.6956000000000002d0
      aa(4,40)=0.19278720000000005d0
      aa(5,40)=3.5418080000000005d0
      om(40)=0.0025736d0
      omc(40)=2.d-3
      u(1,40)=0.5723943201639901d0
      u(2,40)=0.4782486751337639d0
      xis(1,40)=0.25186721826493796d0
      xis(2,40)=0.11340642426005143d0
      sig=1.0280764894590586d0
      call orec(iout,'DL_X',x,nn)
      call orec(iout,'DL_Y',y,2*nn)
      call orec(iout,'DL_AA',aa,5*nn)
      call orec(iout,'DL_OM',om,nn)
      call orec(iout,'DL_OMC',omc,nn)
      call orec(iout,'DL_U',u,2*nn)
      call orec(iout,'DL_XIS',xis,2*nn)
      sc(1)=sig
      call orec(iout,'DL_SIG',sc,1)
      call delta1(x,y,d1,d1as,aa,om,sig,2,5,nn,el)
      call orec(iout,'DL_D1',d1,nn)
      call orec(iout,'DL_D1A',d1as,nn)
      call delta1(x,y,d1,d1as,aa,om,sig,2,5,nn,0.d0)
      call orec(iout,'DL_D10',d1,nn)
      call orec(iout,'DL_D10A',d1as,nn)
c  delta2 with dom(nn) /= 0 reads f3int(n) (delta2.d.f:155), a static
c  array: zeros on the first call of the process, then whatever the last
c  call left in it (#1320). First call of the run, rotation not constant:
      call delta2(x,y,d2,d2as,xis,aa,om,sig,2,5,nn,el)
      call orec(iout,'DL_D2F',d2,nn)
      call orec(iout,'DL_D2FA',d2as,nn)
      call delta2(x,y,d2,d2as,xis,aa,omc,sig,2,5,nn,el)
      call orec(iout,'DL_D2',d2,nn)
      call orec(iout,'DL_D2A',d2as,nn)
c  after the constant-rotation call: f3int = f3aint + f3bint of that call
      call delta2(x,y,d2,d2as,xis,aa,om,sig,2,5,nn,el)
      call orec(iout,'DL_D2N',d2,nn)
      call orec(iout,'DL_D2NA',d2as,nn)
c  a constant-rotation call on the first 20 points, then a 40-point call
c  that reads f3int(1:20) from it and f3int(21:40) from the call above
      call delta2(x,y,d2,d2as,xis,aa,omc,sig,2,5,20,el)
      call orec(iout,'DL_D2H',d2,20)
      call delta2(x,y,d2,d2as,xis,aa,om,sig,2,5,nn,el)
      call orec(iout,'DL_D2M',d2,nn)
      call delta3(x,y,d3,d3as,u,aa,om,sig,2,5,nn,el)
      call orec(iout,'DL_D3',d3,nn)
      sc(1)=d3as(nn)
      call orec(iout,'DL_D3A',sc,1)
      return
      end
c  delta1/2/3 on four-point models (each pow site visible in output)
      subroutine dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      implicit double precision(a-h,o-z)
      dimension x(nn),y(2,nn),aa(5,nn),om(nn),omc(nn),u(2,nn)
      dimension xis(2,nn),d1(nn),d1as(nn),d2(nn),d2as(nn)
      dimension d3(20001),d3as(20001),sc(8)
      common/csumma/ cs(50)
      common/crot_split/ beta, split(1)
      el=2.d0
      call orec(iout,'DM_X',x,nn)
      call orec(iout,'DM_Y',y,2*nn)
      call orec(iout,'DM_AA',aa,5*nn)
      call orec(iout,'DM_OM',om,nn)
      call orec(iout,'DM_OMC',omc,nn)
      call orec(iout,'DM_U',u,2*nn)
      call orec(iout,'DM_XIS',xis,2*nn)
      sc(1)=sig
      call orec(iout,'DM_SIG',sc,1)
      call delta1(x,y,d1,d1as,aa,om,sig,2,5,nn,el)
      call orec(iout,'DM_D1',d1,nn)
      call delta1(x,y,d1,d1as,aa,om,sig,2,5,nn,0.d0)
      call orec(iout,'DM_D10',d1,nn)
      call delta2(x,y,d2,d2as,xis,aa,omc,sig,2,5,nn,el)
      call orec(iout,'DM_D2',d2,nn)
      call delta3(x,y,d3,d3as,u,aa,om,sig,2,5,nn,el)
      call orec(iout,'DM_D3',d3,nn)
      sc(1)=d3as(nn)
      call orec(iout,'DM_D3A',sc,1)
      return
      end
      subroutine dltsn(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=4)
      dimension x(nn),y(2,nn),aa(5,nn),om(nn),omc(nn),u(2,nn)
      dimension xis(2,nn)
      common/csumma/ cs(50)
      common/crot_split/ beta, split(1)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=98
      istder=98
      x(1)=0.024586681790030616d0
      y(1,1)=1.0234424887334301d0
      y(2,1)=0.30768239082235815d0
      aa(1,1)=1.1424192845724428d0
      aa(2,1)=0.4245866817900306d0
      aa(3,1)=1.6024586681790032d0
      aa(4,1)=0.010120900984288845d0
      aa(5,1)=0.8018135147643327d0
      om(1)=0.0020147520090740187d0
      omc(1)=2.d-3
      u(1,1)=0.5014236644101955d0
      u(2,1)=0.5200728634542514d0
      xis(1,1)=0.2820092313445362d0
      xis(2,1)=0.28845572166977484d0
      x(2)=0.10105622957377997d0
      y(1,2)=1.0044383040004567d0
      y(2,2)=0.3489068613396755d0
      aa(1,2)=0.9804036519718743d0
      aa(2,2)=0.5010562295737799d0
      aa(3,2)=1.610105622957378d0
      aa(4,2)=0.012042472307133704d0
      aa(5,2)=0.8306370846070056d0
      om(2)=0.002060633737744268d0
      omc(2)=2.d-3
      u(1,2)=0.6915440316285856d0
      u(2,2)=0.5910770194604227d0
      xis(1,2)=0.13075476787060544d0
      xis(2,2)=0.10591539703206232d0
      x(3)=0.16370061824963064d0
      y(1,3)=0.43770359198212955d0
      y(2,3)=0.4176633048941132d0
      aa(1,3)=0.8649533711352203d0
      aa(2,3)=0.5637006182496307d0
      aa(3,3)=1.6163700618249632d0
      aa(4,3)=0.015359578483062263d0
      aa(5,3)=0.880393677245934d0
      om(3)=0.0020982203709497783d0
      omc(3)=2.d-3
      u(1,3)=0.885526544349992d0
      u(2,3)=0.3288036570251123d0
      xis(1,3)=0.13488901219741845d0
      xis(2,3)=0.22071009233569833d0
      x(4)=0.29803817848906833d0
      y(1,4)=0.3806198180842482d0
      y(2,4)=0.314052698767004d0
      aa(1,4)=0.6611630484497061d0
      aa(2,4)=0.6980381784890684d0
      aa(3,4)=1.629803817848907d0
      aa(4,4)=0.027765351167416352d0
      aa(5,4)=1.0664802675112453d0
      om(4)=0.002178822907093441d0
      omc(4)=2.d-3
      u(1,4)=0.869180737186923d0
      u(2,4)=0.4228428064739862d0
      xis(1,4)=0.2617497595351458d0
      xis(2,4)=0.1556185946005958d0
      sig=1.063925589956974d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.03866757131551312d0
      y(1,1)=0.7096508772996779d0
      y(2,1)=0.2850901715092502d0
      aa(1,1)=1.1106955205248235d0
      aa(2,1)=0.43866757131551315d0
      aa(3,1)=1.6038667571315515d0
      aa(4,1)=0.010299036214288059d0
      aa(5,1)=0.804485543214321d0
      om(1)=0.002023200542789308d0
      omc(1)=2.d-3
      u(1,1)=0.7827009021951499d0
      u(2,1)=0.3190776641566514d0
      xis(1,1)=0.24500167287455454d0
      xis(2,1)=0.13770551426044308d0
      x(2)=0.14609100352192608d0
      y(1,2)=0.35298752908946934d0
      y(2,2)=0.5536212181247767d0
      aa(1,2)=0.8959591574494443d0
      aa(2,2)=0.5460910035219261d0
      aa(3,2)=1.6146091003521927d0
      aa(4,2)=0.014268516262008684d0
      aa(5,2)=0.8640277439301303d0
      om(2)=0.0020876546021131553d0
      omc(2)=2.d-3
      u(1,2)=0.8430978302867485d0
      u(2,2)=0.5739457948381348d0
      xis(1,2)=0.10682646248606416d0
      xis(2,2)=0.17243774727457895d0
      x(3)=0.275061479664687d0
      y(1,3)=0.4195436232143749d0
      y(2,3)=0.6570851164820257d0
      aa(1,3)=0.6922546480559907d0
      aa(2,3)=0.675061479664687d0
      aa(3,3)=1.6275061479664688d0
      aa(4,3)=0.02513176351906541d0
      aa(5,3)=1.026976452785981d0
      om(3)=0.002165036887798812d0
      omc(3)=2.d-3
      u(1,3)=0.8231789033090919d0
      u(2,3)=0.4909516772070228d0
      xis(1,3)=0.239346751975531d0
      xis(2,3)=0.2960792369598509d0
      x(4)=0.3436750920086519d0
      y(1,4)=0.4693020876745616d0
      y(2,4)=0.5564889504065245d0
      aa(1,4)=0.6034882989854298d0
      aa(2,4)=0.7436750920086519d0
      aa(3,4)=1.6343675092008654d0
      aa(4,4)=0.03362251377343107d0
      aa(5,4)=1.154337706601466d0
      om(4)=0.0022062050552051913d0
      omc(4)=2.d-3
      u(1,4)=0.7562995867020179d0
      u(2,4)=0.5786125914936335d0
      xis(1,4)=0.1410326846445419d0
      xis(2,4)=0.23433066302543487d0
      sig=1.1408822201345137d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.03111793297096862d0
      y(1,1)=0.9772423787056757d0
      y(2,1)=0.4490003519319526d0
      aa(1,1)=1.1275934718849134d0
      aa(2,1)=0.4311179329709686d0
      aa(3,1)=1.6031117932970969d0
      aa(4,1)=0.010193665150477139d0
      aa(5,1)=0.8029049772571571d0
      om(1)=0.0020186707597825812d0
      omc(1)=2.d-3
      u(1,1)=0.6299726599033313d0
      u(2,1)=0.5421187930368199d0
      xis(1,1)=0.17053882334997095d0
      xis(2,1)=0.142608185963515d0
      x(2)=0.1467149403360225d0
      y(1,2)=0.5704428052079267d0
      y(2,2)=0.7834972350063114d0
      aa(1,2)=0.8948418109435377d0
      aa(2,2)=0.5467149403360225d0
      aa(3,2)=1.6146714940336024d0
      aa(4,2)=0.01430505474356053d0
      aa(5,2)=0.864575821153408d0
      om(2)=0.0020880289642016135d0
      omc(2)=2.d-3
      u(1,2)=0.647877497013087d0
      u(2,2)=0.46160103024499416d0
      xis(1,2)=0.20352091434694689d0
      xis(2,2)=0.13988360955557233d0
      x(3)=0.22117527304815893d0
      y(1,3)=0.5204926551729538d0
      y(2,3)=0.5819666755728048d0
      aa(1,3)=0.7710292338799927d0
      aa(2,3)=0.621175273048159d0
      aa(3,3)=1.622117527304816d0
      aa(4,3)=0.019783700281585534d0
      aa(5,3)=0.946755504223783d0
      om(3)=0.0021327051638288953d0
      omc(3)=2.d-3
      u(1,3)=0.6847955025656378d0
      u(2,3)=0.5415373570977807d0
      xis(1,3)=0.2958693103035336d0
      xis(2,3)=0.28257780516821723d0
      x(4)=0.27734173300528614d0
      y(1,4)=0.5784596360702445d0
      y(2,4)=0.3322033464803864d0
      aa(1,4)=0.6891048040101097d0
      aa(2,4)=0.6773417330052862d0
      aa(3,4)=1.6277341733005286d0
      aa(4,4)=0.025383687373275086d0
      aa(5,4)=1.0307553105991263d0
      om(4)=0.0021664050398031718d0
      omc(4)=2.d-3
      u(1,4)=0.639918239952431d0
      u(2,4)=0.5472388820573859d0
      xis(1,4)=0.15398906879329327d0
      xis(2,4)=0.13742328968413747d0
      sig=1.9070798568662009d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02396536457394838d0
      y(1,1)=1.1719490388432998d0
      y(2,1)=0.674354592788633d0
      aa(1,1)=1.1438397765047277d0
      aa(2,1)=0.4239653645739484d0
      aa(3,1)=1.6023965364573949d0
      aa(4,1)=0.010114867739832452d0
      aa(5,1)=0.8017230160974869d0
      om(1)=0.002014379218744369d0
      omc(1)=2.d-3
      u(1,1)=0.8740985099652598d0
      u(2,1)=0.5966118093437947d0
      xis(1,1)=0.20744571884536334d0
      xis(2,1)=0.29399373197366696d0
      x(2)=0.08757487581118044d0
      y(1,2)=1.1397943007268736d0
      y(2,2)=0.7328158114625754d0
      aa(1,2)=1.0071975841567407d0
      aa(2,2)=0.4875748758111805d0
      aa(3,2)=1.6087574875811181d0
      aa(4,2)=0.011533871774668737d0
      aa(5,2)=0.8230080766200311d0
      om(2)=0.0020525449254867084d0
      omc(2)=2.d-3
      u(1,2)=0.7958155340294342d0
      u(2,2)=0.34009371045787073d0
      xis(1,2)=0.21322213921690755d0
      xis(2,2)=0.16373205737419053d0
      x(3)=0.19615970125337973d0
      y(1,3)=0.853669172884391d0
      y(2,3)=0.5700927663338986d0
      aa(1,3)=0.8105859922033297d0
      aa(2,3)=0.5961597012533797d0
      aa(3,3)=1.619615970125338d0
      aa(4,3)=0.017695725679163037d0
      aa(5,3)=0.9154358851874456d0
      om(3)=0.002117695820752028d0
      omc(3)=2.d-3
      u(1,3)=0.5918111268981437d0
      u(2,3)=0.3762032527403266d0
      xis(1,3)=0.1431816473473911d0
      xis(2,3)=0.26924054829174576d0
      x(4)=0.31739353908800605d0
      y(1,4)=0.46039189169260825d0
      y(2,4)=0.22763097477761313d0
      aa(1,4)=0.6360580021940263d0
      aa(2,4)=0.7173935390880061d0
      aa(3,4)=1.6317393539088008d0
      aa(4,4)=0.030147731730961927d0
      aa(5,4)=1.102215975964429d0
      om(4)=0.0021904361234528036d0
      omc(4)=2.d-3
      u(1,4)=0.6315552120793517d0
      u(2,4)=0.46451095301142153d0
      xis(1,4)=0.10092748729489527d0
      xis(2,4)=0.1306100807268125d0
      sig=2.229803587668208d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02667247104859151d0
      y(1,1)=1.0076685613299081d0
      y(2,1)=0.7389177192423959d0
      aa(1,1)=1.1376635192482811d0
      aa(2,1)=0.4266724710485915d0
      aa(3,1)=1.6026672471048593d0
      aa(4,1)=0.010142284142367591d0
      aa(5,1)=0.8021342621355139d0
      om(1)=0.002016003482629155d0
      omc(1)=2.d-3
      u(1,1)=0.8001613607446803d0
      u(2,1)=0.5542991794404253d0
      xis(1,1)=0.12501925490047414d0
      xis(2,1)=0.22644997300530728d0
      x(2)=0.07991447323298194d0
      y(1,2)=0.5185498495615734d0
      y(2,2)=0.7427929014497305d0
      aa(1,2)=1.0227474763681226d0
      aa(2,2)=0.479914473232982d0
      aa(3,2)=1.6079914473232984d0
      aa(4,2)=0.011277264606420997d0
      aa(5,2)=0.819158969096315d0
      om(2)=0.0020479486839397893d0
      omc(2)=2.d-3
      u(1,2)=0.574754353609757d0
      u(2,2)=0.3798824139731577d0
      xis(1,2)=0.2669642119151778d0
      xis(2,2)=0.18842151097510446d0
      x(3)=0.17399916566019966d0
      y(1,3)=0.4363360499881203d0
      y(2,3)=0.7574134570440663d0
      aa(1,3)=0.8473200653617899d0
      aa(2,3)=0.5739991656601997d0
      aa(3,3)=1.61739991656602d0
      aa(4,3)=0.01605514193008912d0
      aa(5,3)=0.8908271289513369d0
      om(3)=0.00210439949939612d0
      omc(3)=2.d-3
      u(1,3)=0.8091079746621217d0
      u(2,3)=0.5816477752526026d0
      xis(1,3)=0.19252037902632757d0
      xis(2,3)=0.26606097756904196d0
      x(4)=0.24040669156645886d0
      y(1,4)=0.5015672958187336d0
      y(2,4)=0.2992218324694935d0
      aa(1,4)=0.7419363461615259d0
      aa(2,4)=0.6404066915664589d0
      aa(3,4)=1.624040669156646d0
      aa(4,4)=0.021559075469986096d0
      aa(5,4)=0.9733861320497915d0
      om(4)=0.0021442440149398753d0
      omc(4)=2.d-3
      u(1,4)=0.7217069550189048d0
      u(2,4)=0.5005125321808557d0
      xis(1,4)=0.26255311536272274d0
      xis(2,4)=0.10855010510525638d0
      sig=1.9669152496070383d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.025874689400994317d0
      y(1,1)=0.7699640408704889d0
      y(2,1)=0.2972786675405538d0
      aa(1,1)=1.1394801823169232d0
      aa(2,1)=0.4258746894009943d0
      aa(3,1)=1.6025874689400996d0
      aa(4,1)=0.010133899910319585d0
      aa(5,1)=0.8020084986547938d0
      om(1)=0.0020155248136405966d0
      omc(1)=2.d-3
      u(1,1)=0.5333173080631328d0
      u(2,1)=0.42970245313666156d0
      xis(1,1)=0.27471369813669144d0
      xis(2,1)=0.1416634683259103d0
      x(2)=0.12497201005847278d0
      y(1,2)=0.6364915571867084d0
      y(2,2)=0.2013526286596235d0
      aa(1,2)=0.9346132577621629d0
      aa(2,2)=0.5249720100584728d0
      aa(3,2)=1.6124972010058474d0
      aa(4,2)=0.013123600659611004d0
      aa(5,2)=0.8468540098941651d0
      om(2)=0.002074983206035084d0
      omc(2)=2.d-3
      u(1,2)=0.6619439118071617d0
      u(2,2)=0.5321974544510075d0
      xis(1,2)=0.19712520509173212d0
      xis(2,2)=0.2221675747344517d0
      x(3)=0.2065184515303084d0
      y(1,3)=0.4369775191198345d0
      y(2,3)=0.6276068283203606d0
      aa(1,3)=0.7939654390980594d0
      aa(2,3)=0.6065184515303084d0
      aa(3,3)=1.620651845153031d0
      aa(4,3)=0.01852997416449527d0
      aa(5,3)=0.927949612467429d0
      om(3)=0.0021239110709181854d0
      omc(3)=2.d-3
      u(1,3)=0.8469548296027538d0
      u(2,3)=0.36580090168660817d0
      xis(1,3)=0.10076822754942183d0
      xis(2,3)=0.23053728140146443d0
      x(4)=0.2998816840351903d0
      y(1,4)=0.8140636414657929d0
      y(2,4)=0.336175774193024d0
      aa(1,4)=0.6587298213803379d0
      aa(2,4)=0.6998816840351902d0
      aa(3,4)=1.6299881684035191d0
      aa(4,4)=0.02798580488395634d0
      aa(5,4)=1.069787073259345d0
      om(4)=0.002179929010421114d0
      omc(4)=2.d-3
      u(1,4)=0.7940053382573646d0
      u(2,4)=0.4709090108924167d0
      xis(1,4)=0.11457380400663027d0
      xis(2,4)=0.1425926896883044d0
      sig=1.6246459469675623d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.03555924691920748d0
      y(1,1)=0.6076519529392654d0
      y(2,1)=0.4801571858148697d0
      aa(1,1)=1.1176218314059543d0
      aa(2,1)=0.4355592469192075d0
      aa(3,1)=1.6035559246919209d0
      aa(4,1)=0.010252892008292233d0
      aa(5,1)=0.8037933801243835d0
      om(1)=0.002021335548151524d0
      omc(1)=2.d-3
      u(1,1)=0.6781807831722511d0
      u(2,1)=0.31479600023000226d0
      xis(1,1)=0.2863281065231813d0
      xis(2,1)=0.15868708994507433d0
      x(2)=0.1610252566938991d0
      y(1,2)=1.03130033608171d0
      y(2,2)=0.2069072245203522d0
      aa(1,2)=0.8695939011524799d0
      aa(2,2)=0.5610252566938991d0
      aa(3,2)=1.61610252566939d0
      aa(4,2)=0.015185826658667221d0
      aa(5,2)=0.8777873998800083d0
      om(2)=0.0020966151540163396d0
      omc(2)=2.d-3
      u(1,2)=0.8418049552544753d0
      u(2,2)=0.4853719188939769d0
      xis(1,2)=0.2541822365145061d0
      xis(2,2)=0.14647811440433223d0
      x(3)=0.30647281843665014d0
      y(1,3)=1.1177752132750511d0
      y(2,3)=0.20686310335767183d0
      aa(1,3)=0.6501032516083404d0
      aa(2,3)=0.7064728184366502d0
      aa(3,3)=1.630647281843665d0
      aa(4,3)=0.028785117688100784d0
      aa(5,3)=1.0817767653215118d0
      om(3)=0.00218388369106199d0
      omc(3)=2.d-3
      u(1,3)=0.8437722587160588d0
      u(2,3)=0.3727341444920603d0
      xis(1,3)=0.18756325288751036d0
      xis(2,3)=0.2877870591784867d0
      x(4)=0.3588861916369177d0
      y(1,4)=1.074377667011158d0
      y(2,4)=0.23890643820056606d0
      aa(1,4)=0.585405314428436d0
      aa(2,4)=0.7588861916369177d0
      aa(3,4)=1.6358886191636919d0
      aa(4,4)=0.035759859709530085d0
      aa(5,4)=1.1863978956429513d0
      om(4)=0.002215331714982151d0
      omc(4)=2.d-3
      u(1,4)=0.8514824185994698d0
      u(2,4)=0.49250841111300425d0
      xis(1,4)=0.29429176034250504d0
      xis(2,4)=0.2084100585827744d0
      sig=1.9186482969812357d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02471354302951873d0
      y(1,1)=0.4984038772822118d0
      y(2,1)=0.785986078703963d0
      aa(1,1)=1.1421294638880968d0
      aa(2,1)=0.42471354302951875d0
      aa(3,1)=1.602471354302952d0
      aa(4,1)=0.010122151841814375d0
      aa(5,1)=0.8018322776272157d0
      om(1)=0.0020148281258177115d0
      omc(1)=2.d-3
      u(1,1)=0.8479142115259388d0
      u(2,1)=0.4399182428125555d0
      xis(1,1)=0.22468920149897284d0
      xis(2,1)=0.29719977228269834d0
      x(2)=0.07862217331718988d0
      y(1,2)=0.5681857465968649d0
      y(2,2)=0.24806501374587378d0
      aa(1,2)=1.025394288324739d0
      aa(2,2)=0.4786221733171899d0
      aa(3,2)=1.607862217331719d0
      aa(4,2)=0.01123628922742365d0
      aa(5,2)=0.8185443384113548d0
      om(2)=0.0020471733039903136d0
      omc(2)=2.d-3
      u(1,2)=0.6777835856525503d0
      u(2,2)=0.5415807669617717d0
      xis(1,2)=0.17931053248658238d0
      xis(2,2)=0.22462424928702526d0
      x(3)=0.13799939350014992d0
      y(1,3)=1.1053539825837997d0
      y(2,3)=0.5004940058393499d0
      aa(1,3)=0.9105766214419885d0
      aa(2,3)=0.5379993935001499d0
      aa(3,3)=1.613799939350015d0
      aa(4,3)=0.013808766521281844d0
      aa(5,3)=0.8571314978192277d0
      om(3)=0.00208279963610009d0
      omc(3)=2.d-3
      u(1,3)=0.621312591267753d0
      u(2,3)=0.33598737649825994d0
      xis(1,3)=0.22802727157043579d0
      xis(2,3)=0.18008802463457602d0
      x(4)=0.23586601030235588d0
      y(1,4)=1.1279284700425039d0
      y(2,4)=0.6079272544772891d0
      aa(1,4)=0.7487048260868944d0
      aa(2,4)=0.6358660103023559d0
      aa(3,4)=1.6235866010302358d0
      aa(4,4)=0.021126554963190214d0
      aa(5,4)=0.9668983244478532d0
      om(4)=0.002141519606181414d0
      omc(4)=2.d-3
      u(1,4)=0.5576652236476703d0
      u(2,4)=0.5738584133244982d0
      xis(1,4)=0.1806593520063499d0
      xis(2,4)=0.2746363804190207d0
      sig=2.546676621102331d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02823251092063898d0
      y(1,1)=0.680606791355141d0
      y(2,1)=0.6900246192050776d0
      aa(1,1)=1.1341194501105385d0
      aa(2,1)=0.428232510920639d0
      aa(3,1)=1.602823251092064d0
      aa(4,1)=0.0101594149345768d0
      aa(5,1)=0.802391224018652d0
      om(1)=0.0020169395065523835d0
      omc(1)=2.d-3
      u(1,1)=0.6978079808920612d0
      u(2,1)=0.3045586451641426d0
      xis(1,1)=0.21965735142382037d0
      xis(2,1)=0.16558492761577542d0
      x(2)=0.15093793042757897d0
      y(1,2)=1.0567623380410391d0
      y(2,2)=0.7492603173346102d0
      aa(1,2)=0.8873158216580241d0
      aa(2,2)=0.550937930427579d0
      aa(3,2)=1.615093793042758d0
      aa(4,2)=0.014556451768352133d0
      aa(5,2)=0.868346776525282d0
      om(2)=0.0020905627582565476d0
      omc(2)=2.d-3
      u(1,2)=0.7683187602030206d0
      u(2,2)=0.41923902504747546d0
      xis(1,2)=0.12142713776232446d0
      xis(2,2)=0.2301718221853551d0
      x(3)=0.30018876862689353d0
      y(1,3)=0.8101209693210722d0
      y(2,3)=0.6293836432231534d0
      aa(1,3)=0.658325374036116d0
      aa(2,3)=0.7001887686268935d0
      aa(3,3)=1.6300188768626895d0
      aa(4,3)=0.028022659361946124d0
      aa(5,3)=1.0703398904291919d0
      om(3)=0.0021801132611761363d0
      omc(3)=2.d-3
      u(1,3)=0.522661265801821d0
      u(2,3)=0.33400280139582145d0
      xis(1,3)=0.2713720286400847d0
      xis(2,3)=0.16046936598562883d0
      x(4)=0.3735367972698139d0
      y(1,4)=0.8792228932641046d0
      y(2,4)=0.2435520151467285d0
      aa(1,4)=0.5685010960951355d0
      aa(2,4)=0.773536797269814d0
      aa(3,4)=1.6373536797269814d0
      aa(4,4)=0.03790594778291801d0
      aa(5,4)=1.2185892167437702d0
      om(4)=0.0022241220783618884d0
      omc(4)=2.d-3
      u(1,4)=0.6342530045279609d0
      u(2,4)=0.45864839048789763d0
      xis(1,4)=0.28328156454002296d0
      xis(2,4)=0.18343618911964055d0
      sig=1.5802765796787084d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.025138050666874554d0
      y(1,1)=0.69247241598846d0
      y(2,1)=0.6117541553577203d0
      aa(1,1)=1.1411601900499277d0
      aa(2,1)=0.4251380506668746d0
      aa(3,1)=1.6025138050666876d0
      aa(4,1)=0.01012638431826607d0
      aa(5,1)=0.801895764773991d0
      om(1)=0.0020150828304001246d0
      omc(1)=2.d-3
      u(1,1)=0.6530806620906272d0
      u(2,1)=0.4224793602590103d0
      xis(1,1)=0.2513767608950809d0
      xis(2,1)=0.16585878881765515d0
      x(2)=0.08614347469336162d0
      y(1,2)=0.5461250096985185d0
      y(2,2)=0.48632727862704306d0
      aa(1,2)=1.0100851229064862d0
      aa(2,2)=0.4861434746933616d0
      aa(3,2)=1.6086143474693362d0
      aa(4,2)=0.011484139646449166d0
      aa(5,2)=0.8222620946967375d0
      om(2)=0.002051686084816017d0
      omc(2)=2.d-3
      u(1,2)=0.8661293303795845d0
      u(2,2)=0.40419043040242064d0
      xis(1,2)=0.16740848494647703d0
      xis(2,2)=0.26245548461859686d0
      x(3)=0.17611076189306657d0
      y(1,3)=0.6220544145064996d0
      y(2,3)=0.24545194889856953d0
      aa(1,3)=0.843749215146831d0
      aa(2,3)=0.5761107618930665d0
      aa(3,3)=1.6176110761893068d0
      aa(4,3)=0.016203000090911277d0
      aa(5,3)=0.8930450013636692d0
      om(3)=0.00210566645713584d0
      omc(3)=2.d-3
      u(1,3)=0.7794435261098782d0
      u(2,3)=0.4914266505989825d0
      xis(1,3)=0.14825914041771104d0
      xis(2,3)=0.1199026257845161d0
      x(4)=0.31047410759862787d0
      y(1,4)=1.142734288292544d0
      y(2,4)=0.33697557778312637d0
      aa(1,4)=0.6449215107160973d0
      aa(2,4)=0.7104741075986278d0
      aa(3,4)=1.631047410759863d0
      aa(4,4)=0.029278834297832873d0
      aa(5,4)=1.0891825144674931d0
      om(4)=0.0021862844645591764d0
      omc(4)=2.d-3
      u(1,4)=0.7419128284329375d0
      u(2,4)=0.4841490245817832d0
      xis(1,4)=0.2625811093713747d0
      xis(2,4)=0.2669607412297721d0
      sig=2.6923000150228695d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.03378549463238427d0
      y(1,1)=0.7122578574910781d0
      y(2,1)=0.5362212995784345d0
      aa(1,1)=1.1215936408051144d0
      aa(2,1)=0.4337854946323843d0
      aa(3,1)=1.6033785494632384d0
      aa(4,1)=0.010228291929510974d0
      aa(5,1)=0.8034243789426646d0
      om(1)=0.0020202712967794306d0
      omc(1)=2.d-3
      u(1,1)=0.6241768296608594d0
      u(2,1)=0.34433785319439d0
      xis(1,1)=0.2511488055567026d0
      xis(2,1)=0.14534583278448454d0
      x(2)=0.15037122950081006d0
      y(1,2)=0.8630885927779335d0
      y(2,2)=0.46391157842329556d0
      aa(1,2)=0.8883220771931896d0
      aa(2,2)=0.5503712295008101d0
      aa(3,2)=1.615037122950081d0
      aa(4,2)=0.014522301332317057d0
      aa(5,2)=0.8678345199847559d0
      om(2)=0.002090222737700486d0
      omc(2)=2.d-3
      u(1,2)=0.7626676663429912d0
      u(2,2)=0.48156830182417487d0
      xis(1,2)=0.2752367020466062d0
      xis(2,2)=0.27272703446812707d0
      x(3)=0.21760572976703108d0
      y(1,3)=0.7336695020461346d0
      y(2,3)=0.21445863909538354d0
      aa(1,3)=0.7765533735160353d0
      aa(2,3)=0.6176057297670311d0
      aa(3,3)=1.6217605729767033d0
      aa(4,3)=0.019470450725488433d0
      aa(5,3)=0.9420567608823265d0
      om(3)=0.002130563437860219d0
      omc(3)=2.d-3
      u(1,3)=0.5501854625332001d0
      u(2,3)=0.4605683551586373d0
      xis(1,3)=0.15812516337843913d0
      xis(2,3)=0.10286527621163029d0
      x(4)=0.3143726175355974d0
      y(1,4)=0.6831846949341689d0
      y(2,4)=0.22053380224016653d0
      aa(1,4)=0.6399125975534135d0
      aa(2,4)=0.7143726175355974d0
      aa(3,4)=1.6314372617535597d0
      aa(4,4)=0.029766028531236603d0
      aa(5,4)=1.096490427968549d0
      om(4)=0.0021886235705213582d0
      omc(4)=2.d-3
      u(1,4)=0.8923793515284326d0
      u(2,4)=0.37201109100414653d0
      xis(1,4)=0.29791114302533306d0
      xis(2,4)=0.13105424845262334d0
      sig=2.259828085869584d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.022491192006512298d0
      y(1,1)=1.1253335945150114d0
      y(2,1)=0.7638895089953688d0
      aa(1,1)=1.1472171873847479d0
      aa(2,1)=0.4224911920065123d0
      aa(3,1)=1.6022491192006514d0
      aa(4,1)=0.01010117074357476d0
      aa(5,1)=0.8015175611536215d0
      om(1)=0.002013494715203907d0
      omc(1)=2.d-3
      u(1,1)=0.5767886596612097d0
      u(2,1)=0.47612112403658036d0
      xis(1,1)=0.1285799252056669d0
      xis(2,1)=0.2767952122992845d0
      x(2)=0.07604191418647156d0
      y(1,2)=0.9495591570569399d0
      y(2,2)=0.7505167676962605d0
      aa(1,2)=1.0306995314030722d0
      aa(2,2)=0.47604191418647157d0
      aa(3,2)=1.6076041914186472d0
      aa(4,2)=0.01115647454262854d0
      aa(5,2)=0.8173471181394282d0
      om(2)=0.002045625148511883d0
      omc(2)=2.d-3
      u(1,2)=0.8313319127894445d0
      u(2,2)=0.4473024325635617d0
      xis(1,2)=0.16062775897995585d0
      xis(2,2)=0.25020820779485803d0
      x(3)=0.16397264869134034d0
      y(1,3)=0.7318025252859075d0
      y(2,3)=0.41771890686970126d0
      aa(1,3)=0.864482911830861d0
      aa(2,3)=0.5639726486913403d0
      aa(3,3)=1.616397264869134d0
      aa(4,3)=0.015377405903770743d0
      aa(5,3)=0.8806610885565612d0
      om(3)=0.0020983835892148042d0
      omc(3)=2.d-3
      u(1,3)=0.7075070214863651d0
      u(2,3)=0.3991960919140773d0
      xis(1,3)=0.15276212024552738d0
      xis(2,3)=0.13563114684630967d0
      x(4)=0.2786817029467352d0
      y(1,4)=0.4393366721893911d0
      y(2,4)=0.22813311438646378d0
      aa(1,4)=0.6872605169553806d0
      aa(2,4)=0.6786817029467352d0
      aa(3,4)=1.6278681702946736d0
      aa(4,4)=0.025532698311458477d0
      aa(5,4)=1.0329904746718772d0
      om(4)=0.002167209021768041d0
      omc(4)=2.d-3
      u(1,4)=0.8763699403545512d0
      u(2,4)=0.3442665463791613d0
      xis(1,4)=0.2684809511677616d0
      xis(2,4)=0.26182627028667277d0
      sig=1.1454857753265442d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.037182698338168806d0
      y(1,1)=0.9935913204526767d0
      y(2,1)=0.7256350778011305d0
      aa(1,1)=1.113998906734889d0
      aa(2,1)=0.4371826983381688d0
      aa(3,1)=1.603718269833817d0
      aa(4,1)=0.010276510611141453d0
      aa(5,1)=0.8041476591671218d0
      om(1)=0.0020223096190029014d0
      omc(1)=2.d-3
      u(1,1)=0.5228012510067278d0
      u(2,1)=0.5018886387541773d0
      xis(1,1)=0.166117230153406d0
      xis(2,1)=0.14747066654476707d0
      x(2)=0.13828043040403898d0
      y(1,2)=0.8824401470571199d0
      y(2,2)=0.7569430925481793d0
      aa(1,2)=0.9100649539840099d0
      aa(2,2)=0.538280430404039d0
      aa(3,2)=1.613828043040404d0
      aa(4,2)=0.013824295486545254d0
      aa(5,2)=0.8573644322981788d0
      om(2)=0.0020829682582424237d0
      omc(2)=2.d-3
      u(1,2)=0.7461808538452994d0
      u(2,2)=0.36415634470289104d0
      xis(1,2)=0.1999848926241617d0
      xis(2,2)=0.11338526620189554d0
      x(3)=0.19845297752161573d0
      y(1,3)=1.0025250183145975d0
      y(2,3)=0.6397471652314466d0
      aa(1,3)=0.8068767098764066d0
      aa(2,3)=0.5984529775216157d0
      aa(3,3)=1.6198452977521616d0
      aa(4,3)=0.017876716857438982d0
      aa(5,3)=0.9181507528615848d0
      om(3)=0.0021190717865129695d0
      omc(3)=2.d-3
      u(1,3)=0.797035225256423d0
      u(2,3)=0.5620040420121033d0
      xis(1,3)=0.23624924859005803d0
      xis(2,3)=0.184598183020306d0
      x(4)=0.3267788926569534d0
      y(1,4)=0.36426912511283804d0
      y(2,4)=0.5312606575147519d0
      aa(1,4)=0.6242301000401562d0
      aa(2,4)=0.7267788926569534d0
      aa(3,4)=1.6326778892656955d0
      aa(4,4)=0.03135688893722094d0
      aa(5,4)=1.120353334058314d0
      om(4)=0.002196067335594172d0
      omc(4)=2.d-3
      u(1,4)=0.6229557595812427d0
      u(2,4)=0.35310493114349745d0
      xis(1,4)=0.27315797571201905d0
      xis(2,4)=0.14562931591787748d0
      sig=1.0004806877519918d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02646175128934186d0
      y(1,1)=0.606287144973841d0
      y(2,1)=0.2950665736097296d0
      aa(1,1)=1.1381430766591716d0
      aa(2,1)=0.4264617512893419d0
      aa(3,1)=1.6026461751289343d0
      aa(4,1)=0.010140044856259797d0
      aa(5,1)=0.802100672843897d0
      om(1)=0.002015877050773605d0
      omc(1)=2.d-3
      u(1,1)=0.5171566547263542d0
      u(2,1)=0.4949859879838603d0
      xis(1,1)=0.21842970688550883d0
      xis(2,1)=0.2464773260112525d0
      x(2)=0.13871708358639764d0
      y(1,2)=0.5090530439528079d0
      y(2,2)=0.7042078941962155d0
      aa(1,2)=0.9092705354032804d0
      aa(2,2)=0.5387170835863977d0
      aa(3,2)=1.6138717083586398d0
      aa(4,2)=0.013848485855743126d0
      aa(5,2)=0.8577272878361469d0
      om(2)=0.0020832302501518386d0
      omc(2)=2.d-3
      u(1,2)=0.6462062295493975d0
      u(2,2)=0.5689680577941446d0
      xis(1,2)=0.14624660261948028d0
      xis(2,2)=0.22880052498132075d0
      x(3)=0.1921408385095565d0
      y(1,3)=0.6410176650889368d0
      y(2,3)=0.5043751879868995d0
      aa(1,3)=0.8171275141537483d0
      aa(2,3)=0.5921408385095566d0
      aa(3,3)=1.6192140838509557d0
      aa(4,3)=0.01738362036463109d0
      aa(5,3)=0.9107543054694665d0
      om(3)=0.002115284503105734d0
      omc(3)=2.d-3
      u(1,3)=0.8819684284434978d0
      u(2,3)=0.34574621469640393d0
      xis(1,3)=0.2657660244180221d0
      xis(2,3)=0.14667342174656056d0
      x(4)=0.2950260264272336d0
      y(1,4)=0.6831086742123722d0
      y(2,4)=0.6788895465294645d0
      aa(1,4)=0.6651581174015873d0
      aa(2,4)=0.6950260264272337d0
      aa(3,4)=1.6295026026427235d0
      aa(4,4)=0.027408071253888548d0
      aa(5,4)=1.0611210688083283d0
      om(4)=0.00217701561585634d0
      omc(4)=2.d-3
      u(1,4)=0.657877108179526d0
      u(2,4)=0.5033571247428121d0
      xis(1,4)=0.27222301887594935d0
      xis(2,4)=0.10785108501305984d0
      sig=1.959199221018714d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.021859797947512777d0
      y(1,1)=0.6850686922888239d0
      y(2,1)=0.2423532145639369d0
      aa(1,1)=1.1486667946985547d0
      aa(2,1)=0.4218597979475128d0
      aa(3,1)=1.6021859797947513d0
      aa(4,1)=0.010095570153261216d0
      aa(5,1)=0.8014335522989183d0
      om(1)=0.002013115878768508d0
      omc(1)=2.d-3
      u(1,1)=0.703737311061572d0
      u(2,1)=0.3723367630761801d0
      xis(1,1)=0.10888467605164834d0
      xis(2,1)=0.24527691759210257d0
      x(2)=0.1211784283625587d0
      y(1,2)=0.43404833186065817d0
      y(2,2)=0.40641642955280555d0
      aa(1,2)=0.9417312899477941d0
      aa(2,2)=0.5211784283625587d0
      aa(3,2)=1.612117842836256d0
      aa(4,2)=0.012936842300083955d0
      aa(5,2)=0.8440526345012593d0
      om(2)=0.0020727070570175352d0
      omc(2)=2.d-3
      u(1,2)=0.5686122322946106d0
      u(2,2)=0.4735876060906645d0
      xis(1,2)=0.11098729579985045d0
      xis(2,2)=0.11591760606486444d0
      x(3)=0.17928139559235018d0
      y(1,3)=0.7342233406867505d0
      y(2,3)=0.5328098900749898d0
      aa(1,3)=0.8384157042381137d0
      aa(2,3)=0.5792813955923501d0
      aa(3,3)=1.617928139559235d0
      aa(4,3)=0.01642836376110815d0
      aa(5,3)=0.8964254564166223d0
      om(3)=0.00210756883735541d0
      omc(3)=2.d-3
      u(1,3)=0.552203796189348d0
      u(2,3)=0.47860769266213926d0
      xis(1,3)=0.16298944096950274d0
      xis(2,3)=0.1282967165811932d0
      x(4)=0.28425728123616983d0
      y(1,4)=1.1712969690928816d0
      y(2,4)=0.7615050608748513d0
      aa(1,4)=0.6796393387691826d0
      aa(2,4)=0.6842572812361698d0
      aa(3,4)=1.628425728123617d0
      aa(4,4)=0.026160440387155794d0
      aa(5,4)=1.042406605807337d0
      om(4)=0.0021705543687417016d0
      omc(4)=2.d-3
      u(1,4)=0.7869095126317124d0
      u(2,4)=0.5146352141158584d0
      xis(1,4)=0.22895645402209777d0
      xis(2,4)=0.1947494812058307d0
      sig=2.5324963355499395d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.0395993357594399d0
      y(1,1)=0.8879339406801448d0
      y(2,1)=0.7671872211268693d0
      aa(1,1)=1.108627634717621d0
      aa(2,1)=0.43959933575943994d0
      aa(3,1)=1.603959933575944d0
      aa(4,1)=0.01031362147851777d0
      aa(5,1)=0.8047043221777667d0
      om(1)=0.002023759601455664d0
      omc(1)=2.d-3
      u(1,1)=0.6048887715188724d0
      u(2,1)=0.555546144220632d0
      xis(1,1)=0.2123774452215016d0
      xis(2,1)=0.15166403709041346d0
      x(2)=0.18071796358941888d0
      y(1,2)=0.8326548200429176d0
      y(2,2)=0.4899498579893449d0
      aa(1,2)=0.836010279111687d0
      aa(2,2)=0.5807179635894189d0
      aa(3,2)=1.618071796358942d0
      aa(4,2)=0.016531796472781305d0
      aa(5,2)=0.8979769470917196d0
      om(2)=0.0021084307781536514d0
      omc(2)=2.d-3
      u(1,2)=0.5368874199879363d0
      u(2,2)=0.40736747195086986d0
      xis(1,2)=0.16780867251672163d0
      xis(2,2)=0.1663175411039871d0
      x(3)=0.24011323005800334d0
      y(1,3)=0.8812283104787688d0
      y(2,3)=0.6214297988899457d0
      aa(1,3)=0.7423719334957829d0
      aa(2,3)=0.6401132300580034d0
      aa(3,3)=1.6240113230058004d0
      aa(4,3)=0.02153087264977753d0
      aa(5,3)=0.972963089746663d0
      om(3)=0.002144067938034802d0
      omc(3)=2.d-3
      u(1,3)=0.5397521444995701d0
      u(2,3)=0.3881059488250591d0
      xis(1,3)=0.2479810851744958d0
      xis(2,3)=0.260779469845292d0
      x(4)=0.3086275381976273d0
      y(1,4)=0.5819157111563117d0
      y(2,4)=0.722950735752026d0
      aa(1,4)=0.6473076989215376d0
      aa(2,4)=0.7086275381976272d0
      aa(3,4)=1.6308627538197629d0
      aa(4,4)=0.02905019146678558d0
      aa(5,4)=1.0857528720017837d0
      om(4)=0.002185176522918576d0
      omc(4)=2.d-3
      u(1,4)=0.5667467801175721d0
      u(2,4)=0.4938688020309381d0
      xis(1,4)=0.14567832533306235d0
      xis(2,4)=0.23606328681591626d0
      sig=2.6514335698351696d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.026453328354146745d0
      y(1,1)=0.8681731626344711d0
      y(2,1)=0.5579810255218557d0
      aa(1,1)=1.1381622498314206d0
      aa(2,1)=0.4264533283541468d0
      aa(3,1)=1.6026453328354147d0
      aa(4,1)=0.010139955716202461d0
      aa(5,1)=0.8020993357430369d0
      om(1)=0.002015871997012488d0
      omc(1)=2.d-3
      u(1,1)=0.787481707816549d0
      u(2,1)=0.43724344344119825d0
      xis(1,1)=0.11352407822114854d0
      xis(2,1)=0.21870037871142026d0
      x(2)=0.15855493995427095d0
      y(1,2)=0.3667555793867114d0
      y(2,2)=0.2730954542113677d0
      aa(1,2)=0.873900876726677d0
      aa(2,2)=0.558554939954271d0
      aa(3,2)=1.6158554939954273d0
      aa(4,2)=0.015027933796780494d0
      aa(5,2)=0.8754190069517074d0
      om(2)=0.0020951329639725628d0
      omc(2)=2.d-3
      u(1,2)=0.8736031448343482d0
      u(2,2)=0.5541792723391376d0
      xis(1,2)=0.11595078670253918d0
      xis(2,2)=0.2631660952406517d0
      x(3)=0.2970765266379047d0
      y(1,3)=0.5023768716357628d0
      y(2,3)=0.34329045020251137d0
      aa(1,3)=0.662435889426149d0
      aa(2,3)=0.6970765266379046d0
      aa(3,3)=1.6297076526637906d0
      aa(4,3)=0.02765089253584834d0
      aa(5,3)=1.0647633880377252d0
      om(3)=0.002178245915982743d0
      omc(3)=2.d-3
      u(1,3)=0.8901701985908392d0
      u(2,3)=0.5842276050725027d0
      xis(1,3)=0.2673132395025903d0
      xis(2,3)=0.2149503610801589d0
      x(4)=0.3902338317919567d0
      y(1,4)=0.6594042994811125d0
      y(2,4)=0.5116676843437151d0
      aa(1,4)=0.5498300179537055d0
      aa(2,4)=0.7902338317919567d0
      aa(3,4)=1.6390233831791958d0
      aa(4,4)=0.040456488695006634d0
      aa(5,4)=1.2568473304250996d0
      om(4)=0.002234140299075174d0
      omc(4)=2.d-3
      u(1,4)=0.8243793802488213d0
      u(2,4)=0.4555492798928765d0
      xis(1,4)=0.16177770755935217d0
      xis(2,4)=0.14873083088696923d0
      sig=1.2803117235746857d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.02181871828901874d0
      y(1,1)=0.5655621059908917d0
      y(2,1)=0.7365077868640795d0
      aa(1,1)=1.1487611722547988d0
      aa(2,1)=0.42181871828901873d0
      aa(3,1)=1.602181871828902d0
      aa(4,1)=0.010095211293555112d0
      aa(5,1)=0.8014281694033267d0
      om(1)=0.0020130912309734112d0
      omc(1)=2.d-3
      u(1,1)=0.864415810603902d0
      u(2,1)=0.4133903247353127d0
      xis(1,1)=0.18847263997080466d0
      xis(2,1)=0.16412475496467482d0
      x(2)=0.08520209048040571d0
      y(1,2)=0.41974719391853593d0
      y(2,2)=0.24800058418987272d0
      aa(1,2)=1.0119886706909d0
      aa(2,2)=0.48520209048040575d0
      aa(3,2)=1.6085202090480406d0
      aa(4,2)=0.011451879244446248d0
      aa(5,2)=0.8217781886666937d0
      om(2)=0.0020511212542882436d0
      omc(2)=2.d-3
      u(1,2)=0.7001248661721188d0
      u(2,2)=0.5326040246085403d0
      xis(1,2)=0.10992739345782097d0
      xis(2,2)=0.2290994918041891d0
      x(3)=0.22790105116497034d0
      y(1,3)=0.5945058707899971d0
      y(2,3)=0.4760938001141426d0
      aa(1,3)=0.7607271357505935d0
      aa(2,3)=0.6279010511649703d0
      aa(3,3)=1.622790105116497d0
      aa(4,3)=0.020387777824419688d0
      aa(5,3)=0.9558166673662953d0
      om(3)=0.002136740630698982d0
      omc(3)=2.d-3
      u(1,3)=0.8238695568652465d0
      u(2,3)=0.4819990642808746d0
      xis(1,3)=0.1911472773747104d0
      xis(2,3)=0.15396355639695034d0
      x(4)=0.2934441126686289d0
      y(1,4)=0.5649720034821772d0
      y(2,4)=0.7197563675377194d0
      aa(1,4)=0.6672658955217222d0
      aa(2,4)=0.6934441126686289d0
      aa(3,4)=1.629344411266863d0
      aa(4,4)=0.027221889451975796d0
      aa(5,4)=1.058328341779637d0
      om(4)=0.0021760664676011773d0
      omc(4)=2.d-3
      u(1,4)=0.882358014989079d0
      u(2,4)=0.4104075436068267d0
      xis(1,4)=0.2225570219402487d0
      xis(2,4)=0.16402219039750743d0
      sig=1.471855325440852d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.026275641810236828d0
      y(1,1)=0.9303829026906514d0
      y(2,1)=0.49914527124326685d0
      aa(1,1)=1.1385667939423707d0
      aa(2,1)=0.42627564181023686d0
      aa(3,1)=1.6026275641810237d0
      aa(4,1)=0.010138081870507973d0
      aa(5,1)=0.8020712280576197d0
      om(1)=0.0020157653850861423d0
      omc(1)=2.d-3
      u(1,1)=0.7933587323149618d0
      u(2,1)=0.4887562250271646d0
      xis(1,1)=0.10013573236691393d0
      xis(2,1)=0.2878995864494027d0
      x(2)=0.10114335874436127d0
      y(1,2)=0.45305319340202027d0
      y(2,2)=0.35961069574365434d0
      aa(1,2)=0.9802328233424009d0
      aa(2,2)=0.5011433587443613d0
      aa(3,2)=1.6101143358744363d0
      aa(4,2)=0.012045995803618113d0
      aa(5,2)=0.8306899370542717d0
      om(2)=0.002060686015246617d0
      omc(2)=2.d-3
      u(1,2)=0.795248357333258d0
      u(2,2)=0.3632257293122475d0
      xis(1,2)=0.11346635554483245d0
      xis(2,2)=0.21430577218287516d0
      x(3)=0.21060585808798987d0
      y(1,3)=1.1353742542246972d0
      y(2,3)=0.3879663751236606d0
      aa(1,3)=0.7875013772602093d0
      aa(2,3)=0.6106058580879898d0
      aa(3,3)=1.621060585808799d0
      aa(4,3)=0.018870965492195708d0
      aa(5,3)=0.9330644823829356d0
      om(3)=0.0021263635148527937d0
      omc(3)=2.d-3
      u(1,3)=0.5093696749656764d0
      u(2,3)=0.44638177804569595d0
      xis(1,3)=0.20656657376067178d0
      xis(2,3)=0.25682783663359976d0
      x(4)=0.3289125031953176d0
      y(1,4)=0.6373409756819318d0
      y(2,4)=0.5712324831396272d0
      aa(1,4)=0.6215720474828953d0
      aa(2,4)=0.7289125031953176d0
      aa(3,4)=1.6328912503195319d0
      aa(4,4)=0.03163668695164197d0
      aa(5,4)=1.1245503042746294d0
      om(4)=0.0021973475019171906d0
      omc(4)=2.d-3
      u(1,4)=0.7356145666836865d0
      u(2,4)=0.5637050128133799d0
      xis(1,4)=0.20762830366787724d0
      xis(2,4)=0.2292943633597705d0
      sig=1.493666167290386d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.026311229294698826d0
      y(1,1)=0.7408052486339365d0
      y(2,1)=0.22217498746080538d0
      aa(1,1)=1.1384857593700446d0
      aa(2,1)=0.42631122929469883d0
      aa(3,1)=1.60263112292947d0
      aa(4,1)=0.010138456157399644d0
      aa(5,1)=0.8020768423609947d0
      om(1)=0.0020157867375768194d0
      omc(1)=2.d-3
      u(1,1)=0.675935429350099d0
      u(2,1)=0.45715294191237266d0
      xis(1,1)=0.1841701031517846d0
      xis(2,1)=0.2685773848572891d0
      x(2)=0.0824556017970285d0
      y(1,2)=0.5714590675235985d0
      y(2,2)=0.7482355230652966d0
      aa(1,2)=1.0175627968131555d0
      aa(2,2)=0.4824556017970285d0
      aa(3,2)=1.608245560179703d0
      aa(4,2)=0.011359785253542027d0
      aa(5,2)=0.8203967788031304d0
      om(2)=0.002049473361078217d0
      omc(2)=2.d-3
      u(1,2)=0.7143123726434019d0
      u(2,2)=0.42888384442556304d0
      xis(1,2)=0.2707262138129627d0
      xis(2,2)=0.12298061833676757d0
      x(3)=0.15162778138621327d0
      y(1,3)=0.49539066269901233d0
      y(2,3)=0.7250382526655526d0
      aa(1,3)=0.8860924344665543d0
      aa(2,3)=0.5516277813862133d0
      aa(3,3)=1.6151627781386215d0
      aa(4,3)=0.014598196817621058d0
      aa(5,3)=0.8689729522643159d0
      om(3)=0.0020909766688317283d0
      omc(3)=2.d-3
      u(1,3)=0.6426465296688476d0
      u(2,3)=0.30298484150319815d0
      xis(1,3)=0.2515586541783663d0
      xis(2,3)=0.13235569575440442d0
      x(4)=0.28686229284781745d0
      y(1,4)=1.120976231511149d0
      y(2,4)=0.7575988444986947d0
      aa(1,4)=0.6761076102134939d0
      aa(2,4)=0.6868622928478174d0
      aa(3,4)=1.628686229284782d0
      aa(4,4)=0.026457995011581394d0
      aa(5,4)=1.046869925173721d0
      om(4)=0.0021721173757086906d0
      omc(4)=2.d-3
      u(1,4)=0.7985457014965242d0
      u(2,4)=0.5311792011638429d0
      xis(1,4)=0.10375053493483091d0
      xis(2,4)=0.10867705140724891d0
      sig=1.2329923942508372d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.027092547858023914d0
      y(1,1)=0.6221032455513223d0
      y(2,1)=0.569594211278273d0
      aa(1,1)=1.1367081085276203d0
      aa(2,1)=0.4270925478580239d0
      aa(3,1)=1.6027092547858024d0
      aa(4,1)=0.010146801229887863d0
      aa(5,1)=0.802202018448318d0
      om(1)=0.0020162555287148143d0
      omc(1)=2.d-3
      u(1,1)=0.7370007027133395d0
      u(2,1)=0.4682745096428612d0
      xis(1,1)=0.13179629140845714d0
      xis(2,1)=0.20581452789940907d0
      x(2)=0.14571445549815867d0
      y(1,2)=0.706770728621887d0
      y(2,2)=0.5316311607461124d0
      aa(1,2)=0.8966341548867209d0
      aa(2,2)=0.5457144554981587d0
      aa(3,2)=1.614571445549816d0
      aa(4,2)=0.014246540508224975d0
      aa(5,2)=0.8636981076233746d0
      om(2)=0.0020874286732988955d0
      omc(2)=2.d-3
      u(1,2)=0.5133301993519219d0
      u(2,2)=0.3776319037189314d0
      xis(1,2)=0.19317725023905907d0
      xis(2,2)=0.26764021573548263d0
      x(3)=0.2655690651689987d0
      y(1,3)=1.1987061277815985d0
      y(2,3)=0.37048368604236914d0
      aa(1,3)=0.7055225298991913d0
      aa(2,3)=0.6655690651689987d0
      aa(3,3)=1.6265569065168999d0
      aa(4,3)=0.024105385674947175d0
      aa(5,3)=1.0115807851242078d0
      om(3)=0.0021593414391013993d0
      omc(3)=2.d-3
      u(1,3)=0.6442844021154036d0
      u(2,3)=0.3011538555113425d0
      xis(1,3)=0.2540207483780693d0
      xis(2,3)=0.17172432167600507d0
      x(4)=0.387428965760162d0
      y(1,4)=0.7052485240952022d0
      y(2,4)=0.4605978850146366d0
      aa(1,4)=0.552923084561076d0
      aa(2,4)=0.7874289657601621d0
      aa(3,4)=1.6387428965760162d0
      aa(4,4)=0.040020240701997764d0
      aa(5,4)=1.2503036105299663d0
      om(4)=0.0022324573794560974d0
      omc(4)=2.d-3
      u(1,4)=0.5076827034118109d0
      u(2,4)=0.4174059416984946d0
      xis(1,4)=0.12606259055937552d0
      xis(2,4)=0.22713478688350414d0
      sig=1.445900215055801d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.021573138384084208d0
      y(1,1)=0.518781408714197d0
      y(2,1)=0.5283456875315675d0
      aa(1,1)=1.1493255361588368d0
      aa(2,1)=0.4215731383840842d0
      aa(3,1)=1.6021573138384084d0
      aa(4,1)=0.01009308005994777d0
      aa(5,1)=0.8013962008992166d0
      om(1)=0.0020129438830304505d0
      omc(1)=2.d-3
      u(1,1)=0.6107940603959479d0
      u(2,1)=0.3135494946574383d0
      xis(1,1)=0.17510004742047403d0
      xis(2,1)=0.18082447598946108d0
      x(2)=0.10816281555706672d0
      y(1,2)=0.8742340464092657d0
      y(2,2)=0.23435890845635335d0
      aa(1,2)=0.9665675665237435d0
      aa(2,2)=0.5081628155570668d0
      aa(3,2)=1.6108162815557068d0
      aa(4,2)=0.012339838933846407d0
      aa(5,2)=0.8350975840076962d0
      om(2)=0.0020648976893342403d0
      omc(2)=2.d-3
      u(1,2)=0.7577835491087177d0
      u(2,2)=0.5423485260027682d0
      xis(1,2)=0.1511088321483513d0
      xis(2,2)=0.14302553182303146d0
      x(3)=0.21979533009822771d0
      y(1,3)=0.7517023147093889d0
      y(2,3)=0.2910983994839813d0
      aa(1,3)=0.7731601257475914d0
      aa(2,3)=0.6197953300982277d0
      aa(3,3)=1.6219795330098228d0
      aa(4,3)=0.01966199742659778d0
      aa(5,3)=0.9449299613989667d0
      om(3)=0.0021318771980589368d0
      omc(3)=2.d-3
      u(1,3)=0.7765355400227333d0
      u(2,3)=0.42568935243781636d0
      xis(1,3)=0.20903230842268902d0
      xis(2,3)=0.18076211718331642d0
      x(4)=0.2861933450936935d0
      y(1,4)=0.43318608808507d0
      y(2,4)=0.3614156459148416d0
      aa(1,4)=0.6770127769225099d0
      aa(2,4)=0.6861933450936935d0
      aa(3,4)=1.6286193345093694d0
      aa(4,4)=0.026381326155183585d0
      aa(5,4)=1.0457198923277538d0
      om(4)=0.002171716007056216d0
      omc(4)=2.d-3
      u(1,4)=0.5805615527289865d0
      u(2,4)=0.5349599653291374d0
      xis(1,4)=0.2702946105162679d0
      xis(2,4)=0.2413033415774437d0
      sig=1.4081705309997523d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.0346837571803226d0
      y(1,1)=0.43015521227798004d0
      y(2,1)=0.6985133083557277d0
      aa(1,1)=1.1195804785717265d0
      aa(2,1)=0.4346837571803226d0
      aa(3,1)=1.6034683757180324d0
      aa(4,1)=0.010240592602428716d0
      aa(5,1)=0.8036088890364308d0
      om(1)=0.0020208102543081935d0
      omc(1)=2.d-3
      u(1,1)=0.8698867093111446d0
      u(2,1)=0.31213734638124274d0
      xis(1,1)=0.23096479060757633d0
      xis(2,1)=0.27074939485432553d0
      x(2)=0.1592318630388747d0
      y(1,2)=1.184460440088652d0
      y(2,2)=0.7615500920370399d0
      aa(1,2)=0.8727185498973683d0
      aa(2,2)=0.5592318630388747d0
      aa(3,2)=1.6159231863038876d0
      aa(4,2)=0.015070957241366192d0
      aa(5,2)=0.8760643586204929d0
      om(2)=0.002095539117823325d0
      omc(2)=2.d-3
      u(1,2)=0.8594256050371476d0
      u(2,2)=0.5505657639963142d0
      xis(1,2)=0.1390962418789208d0
      xis(2,2)=0.19925511441385302d0
      x(3)=0.22529287582546864d0
      y(1,3)=0.8544244621703279d0
      y(2,3)=0.3324439611509806d0
      aa(1,3)=0.7647057230935493d0
      aa(2,3)=0.6252928758254687d0
      aa(3,3)=1.622529287582547d0
      aa(4,3)=0.02015137597954201d0
      aa(5,3)=0.9522706396931302d0
      om(3)=0.002135175725495281d0
      omc(3)=2.d-3
      u(1,3)=0.6186730570162504d0
      u(2,3)=0.5602831362427323d0
      xis(1,3)=0.12649355565032194d0
      xis(2,3)=0.16616297346736386d0
      x(4)=0.3095378132020572d0
      y(1,4)=0.8746974384619275d0
      y(2,4)=0.4048248072652949d0
      aa(1,4)=0.646130314952922d0
      aa(2,4)=0.7095378132020572d0
      aa(3,4)=1.6309537813202057d0
      aa(4,4)=0.029162731560382335d0
      aa(5,4)=1.087440973405735d0
      om(4)=0.0021857226879212345d0
      omc(4)=2.d-3
      u(1,4)=0.6594971341828851d0
      u(2,4)=0.4613537000602256d0
      xis(1,4)=0.2931147009710987d0
      xis(2,4)=0.10614657828943828d0
      sig=1.0802911572033338d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      x(1)=0.021818659121605095d0
      y(1,1)=0.8762295131666866d0
      y(2,1)=0.6577700025018707d0
      aa(1,1)=1.1487613081932617d0
      aa(2,1)=0.4218186591216051d0
      aa(3,1)=1.6021818659121605d0
      aa(4,1)=0.01009521077717296d0
      aa(5,1)=0.8014281616575945d0
      om(1)=0.0020130911954729627d0
      omc(1)=2.d-3
      u(1,1)=0.6837451478434852d0
      u(2,1)=0.3921279838773051d0
      xis(1,1)=0.23888645387665153d0
      xis(2,1)=0.12513066624566382d0
      x(2)=0.10664515430321456d0
      y(1,2)=1.1974874633993742d0
      y(2,2)=0.28126893425622834d0
      aa(1,2)=0.9695058679038615d0
      aa(2,2)=0.5066451543032146d0
      aa(3,2)=1.6106645154303216d0
      aa(4,2)=0.01227463778727129d0
      aa(5,2)=0.8341195668090694d0
      om(2)=0.002063987092581929d0
      omc(2)=2.d-3
      u(1,2)=0.8484228759782075d0
      u(2,2)=0.5953744794731879d0
      xis(1,2)=0.12930387632646476d0
      xis(2,2)=0.22636351293866028d0
      x(3)=0.18348656403219057d0
      y(1,3)=0.9349566985629789d0
      y(2,3)=0.29671205696878333d0
      aa(1,3)=0.8313939149168531d0
      aa(2,3)=0.5834865640321906d0
      aa(3,3)=1.6183486564032192d0
      aa(4,3)=0.016733463836067834d0
      aa(5,3)=0.9010019575410175d0
      om(3)=0.0021100919384193146d0
      omc(3)=2.d-3
      u(1,3)=0.7300632761482144d0
      u(2,3)=0.38335488100396325d0
      xis(1,3)=0.22774923211432013d0
      xis(2,3)=0.10892388354281923d0
      x(4)=0.27593228095161904d0
      y(1,4)=1.132898508930133d0
      y(2,4)=0.5460748139721135d0
      aa(1,4)=0.6910500648362613d0
      aa(2,4)=0.6759322809516191d0
      aa(3,4)=1.627593228095162d0
      aa(4,4)=0.025227724734232647d0
      aa(5,4)=1.0284158710134896d0
      om(4)=0.0021655593685709715d0
      omc(4)=2.d-3
      u(1,4)=0.765534608022124d0
      u(2,4)=0.548773436009689d0
      xis(1,4)=0.18089273063113248d0
      xis(2,4)=0.1873864345483423d0
      sig=2.2208751905025963d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  models chosen so glibc pow and crlibm pow differ at one site of delta3
c  x**3: glibc and crlibm pow differ in delta3 output
      x(1)=0.021681810401412486d0
      y(1,1)=0.9455987745338754d0
      y(2,1)=0.4359703046488808d0
      aa(1,1)=0.8018039655468228d0
      aa(2,1)=0.4216818104014125d0
      aa(3,1)=1.60846731038918d0
      aa(4,1)=0.02611178727809374d0
      aa(5,1)=0.8621943189686145d0
      om(1)=0.0021628408561348766d0
      omc(1)=2.d-3
      u(1,1)=0.47998205742927125d0
      u(2,1)=0.48755416598783885d0
      xis(1,1)=0.19836133760588437d0
      xis(2,1)=0.26372885825932035d0
      x(2)=0.0837430803316168d0
      y(1,2)=0.3017816793304378d0
      y(2,2)=0.37154856570796074d0
      aa(1,2)=1.1723945520315824d0
      aa(2,2)=0.48374308033161684d0
      aa(3,2)=1.6057435748047406d0
      aa(4,2)=0.014279213510240026d0
      aa(5,2)=0.8869403521256473d0
      om(2)=0.002022231408002873d0
      omc(2)=2.d-3
      u(1,2)=0.4033509514063276d0
      u(2,2)=0.5368888435323013d0
      xis(1,2)=0.11389430739356066d0
      xis(2,2)=0.1560255728214821d0
      x(3)=0.09077746108200598d0
      y(1,3)=1.0650087999267759d0
      y(2,3)=0.4964732432366521d0
      aa(1,3)=0.8718083109397641d0
      aa(2,3)=0.490777461082006d0
      aa(3,3)=1.6057206273630942d0
      aa(4,3)=0.019338074866779006d0
      aa(5,3)=1.0654785373164846d0
      om(3)=0.0020443651912850345d0
      omc(3)=2.d-3
      u(1,3)=0.4295668869969893d0
      u(2,3)=0.5730086007686906d0
      xis(1,3)=0.23717618526914266d0
      xis(2,3)=0.1650348529560749d0
      x(4)=0.09948010669682322d0
      y(1,4)=1.0310193444296354d0
      y(2,4)=0.6844315066553648d0
      aa(1,4)=0.6095961235278335d0
      aa(2,4)=0.49948010669682325d0
      aa(3,4)=1.6110258419899608d0
      aa(4,4)=0.03186560686860148d0
      aa(5,4)=0.902422172628613d0
      om(4)=0.0021312274711239605d0
      omc(4)=2.d-3
      u(1,4)=0.7521224326088961d0
      u(2,4)=0.5547703885920794d0
      xis(1,4)=0.11945297325476403d0
      xis(2,4)=0.2508467484951643d0
      sig=1.0343378825555016d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  x**3: glibc and crlibm pow differ in delta3 output
      x(1)=0.04695304382266755d0
      y(1,1)=0.451893052432413d0
      y(2,1)=0.6837190661088033d0
      aa(1,1)=0.7258973307128468d0
      aa(2,1)=0.4469530438226676d0
      aa(3,1)=1.622581302762307d0
      aa(4,1)=0.030316824751170916d0
      aa(5,1)=1.0554044953397494d0
      om(1)=0.0020866392347163964d0
      omc(1)=2.d-3
      u(1,1)=0.8335090230939413d0
      u(2,1)=0.5016909611212035d0
      xis(1,1)=0.21701477043851297d0
      xis(2,1)=0.22541473992996655d0
      x(2)=0.06385871088789706d0
      y(1,2)=0.9634615085881177d0
      y(2,2)=0.3912621344052087d0
      aa(1,2)=0.7345601459898046d0
      aa(2,2)=0.4638587108878971d0
      aa(3,2)=1.614926044278988d0
      aa(4,2)=0.03414903166373803d0
      aa(5,2)=1.0279586710189412d0
      om(2)=0.0020275884628265127d0
      omc(2)=2.d-3
      u(1,2)=0.5786029914872302d0
      u(2,2)=0.5854688513119028d0
      xis(1,2)=0.288961898764557d0
      xis(2,2)=0.14808498151021793d0
      x(3)=0.07478861275937339d0
      y(1,3)=0.49238785685524367d0
      y(2,3)=0.28869500939690934d0
      aa(1,3)=0.7138078097056256d0
      aa(2,3)=0.4747886127593734d0
      aa(3,3)=1.607939889948224d0
      aa(4,3)=0.01162887322154538d0
      aa(5,3)=1.114020027770867d0
      om(3)=0.0020489757648926177d0
      omc(3)=2.d-3
      u(1,3)=0.5864276416546008d0
      u(2,3)=0.31346276244915755d0
      xis(1,3)=0.28979488355230365d0
      xis(2,3)=0.18604023525044386d0
      x(4)=0.17979126175506596d0
      y(1,4)=1.0203484127113398d0
      y(2,4)=0.6912191311273461d0
      aa(1,4)=1.0905165850491791d0
      aa(2,4)=0.579791261755066d0
      aa(3,4)=1.6285477605385723d0
      aa(4,4)=0.02497126756400442d0
      aa(5,4)=0.9857065877668896d0
      om(4)=0.0021904743403510516d0
      omc(4)=2.d-3
      u(1,4)=0.3770511741808622d0
      u(2,4)=0.5709145444360721d0
      xis(1,4)=0.12751308641361417d0
      xis(2,4)=0.17538479166465687d0
      sig=1.030493035926967d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  x**3: glibc and crlibm pow differ in delta3 output
      x(1)=0.15012471830919624d0
      y(1,1)=0.82699198222649d0
      y(2,1)=0.27493563684607747d0
      aa(1,1)=0.6820260038924771d0
      aa(2,1)=0.5501247183091963d0
      aa(3,1)=1.6289458573026305d0
      aa(4,1)=0.03165070755001749d0
      aa(5,1)=1.0889884878812224d0
      om(1)=0.0021127208345579377d0
      omc(1)=2.d-3
      u(1,1)=0.6588840096143357d0
      u(2,1)=0.5136476106718092d0
      xis(1,1)=0.24434645333332178d0
      xis(2,1)=0.17266842129238297d0
      x(2)=0.17154909843124294d0
      y(1,2)=1.0816563301088142d0
      y(2,2)=0.3902611408071206d0
      aa(1,2)=0.8626434697543603d0
      aa(2,2)=0.571549098431243d0
      aa(3,2)=1.6027707997298546d0
      aa(4,2)=0.013777133757285513d0
      aa(5,2)=0.957609098955811d0
      om(2)=0.0021927852195695275d0
      omc(2)=2.d-3
      u(1,2)=0.7892236665030963d0
      u(2,2)=0.5658342235402558d0
      xis(1,2)=0.19351315808503422d0
      xis(2,2)=0.2481598268585906d0
      x(3)=0.27129796004482637d0
      y(1,3)=0.7737693781140955d0
      y(2,3)=0.4460247648354562d0
      aa(1,3)=0.8998588753291821d0
      aa(2,3)=0.6712979600448263d0
      aa(3,3)=1.629432743639036d0
      aa(4,3)=0.022124777201645844d0
      aa(5,3)=0.9862401394352507d0
      om(3)=0.0020361319031902162d0
      omc(3)=2.d-3
      u(1,3)=0.5671313580899687d0
      u(2,3)=0.34534179003584237d0
      xis(1,3)=0.23191565300151584d0
      xis(2,3)=0.18221951221961377d0
      x(4)=0.28388517960856136d0
      y(1,4)=0.8570051152133702d0
      y(2,4)=0.5880128636201714d0
      aa(1,4)=0.734228572202173d0
      aa(2,4)=0.6838851796085614d0
      aa(3,4)=1.623684910829601d0
      aa(4,4)=0.01846784266971909d0
      aa(5,4)=0.8129174847292684d0
      om(4)=0.0021645035441095898d0
      omc(4)=2.d-3
      u(1,4)=0.3880279430510205d0
      u(2,4)=0.5602086556482005d0
      xis(1,4)=0.1211936484461639d0
      xis(2,4)=0.16245817080729677d0
      sig=1.1425084534284113d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  freq**4: glibc and crlibm pow differ in delta3 output
      x(1)=0.09168450126702883d0
      y(1,1)=0.9820055720285996d0
      y(2,1)=0.43482592465285924d0
      aa(1,1)=1.0257066750512371d0
      aa(2,1)=0.49168450126702884d0
      aa(3,1)=1.609356858877002d0
      aa(4,1)=0.014482761176889769d0
      aa(5,1)=0.8880515559949744d0
      om(1)=0.002150047148757389d0
      omc(1)=2.d-3
      u(1,1)=0.790045316652457d0
      u(2,1)=0.5365157539536956d0
      xis(1,1)=0.11890709403800775d0
      xis(2,1)=0.19988270142839693d0
      x(2)=0.1852878086726068d0
      y(1,2)=0.7393074608770769d0
      y(2,2)=0.21785242245085368d0
      aa(1,2)=0.8985168503678655d0
      aa(2,2)=0.5852878086726068d0
      aa(3,2)=1.61685776815633d0
      aa(4,2)=0.033524006644137815d0
      aa(5,2)=0.9455112593641708d0
      om(2)=0.002181273292323021d0
      omc(2)=2.d-3
      u(1,2)=0.692504114046619d0
      u(2,2)=0.35290550567049483d0
      xis(1,2)=0.14489564610238992d0
      xis(2,2)=0.20857971246453588d0
      x(3)=0.2249363631802155d0
      y(1,3)=0.3214735209804443d0
      y(2,3)=0.4282819594242586d0
      aa(1,3)=0.7712858866485783d0
      aa(2,3)=0.6249363631802155d0
      aa(3,3)=1.6247329411211817d0
      aa(4,3)=0.026997887824007562d0
      aa(5,3)=0.8253613410111906d0
      om(3)=0.0020353062391007355d0
      omc(3)=2.d-3
      u(1,3)=0.3914000440930861d0
      u(2,3)=0.5067730809354706d0
      xis(1,3)=0.18882624456195352d0
      xis(2,3)=0.14923301688859292d0
      x(4)=0.30930682807963816d0
      y(1,4)=0.8097629227584058d0
      y(2,4)=0.2548480945936117d0
      aa(1,4)=1.02139343001867d0
      aa(2,4)=0.7093068280796382d0
      aa(3,4)=1.6268669463722423d0
      aa(4,4)=0.02474556361905299d0
      aa(5,4)=1.0043628912159095d0
      om(4)=0.0020136047882525366d0
      omc(4)=2.d-3
      u(1,4)=0.8404612070491171d0
      u(2,4)=0.45589919766711534d0
      xis(1,4)=0.15234720776203908d0
      xis(2,4)=0.21836492753444223d0
      sig=1.098302492707467d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  freq**4: glibc and crlibm pow differ in delta3 output
      x(1)=0.0316495116026628d0
      y(1,1)=0.43728111218691135d0
      y(2,1)=0.4363077110354869d0
      aa(1,1)=0.6774476429753788d0
      aa(2,1)=0.43164951160266285d0
      aa(3,1)=1.627423799158069d0
      aa(4,1)=0.01790565857363037d0
      aa(5,1)=1.146868586301259d0
      om(1)=0.002083124557210972d0
      omc(1)=2.d-3
      u(1,1)=0.5123814687068617d0
      u(2,1)=0.4228140399535498d0
      xis(1,1)=0.18538611451531783d0
      xis(2,1)=0.10131196257914872d0
      x(2)=0.239985313497764d0
      y(1,2)=0.6897879447693259d0
      y(2,2)=0.47641509094116236d0
      aa(1,2)=0.9397384979563297d0
      aa(2,2)=0.639985313497764d0
      aa(3,2)=1.616261710800599d0
      aa(4,2)=0.010048998123828154d0
      aa(5,2)=0.981942800111912d0
      om(2)=0.0021654958626820416d0
      omc(2)=2.d-3
      u(1,2)=0.6907700617276461d0
      u(2,2)=0.549367209444538d0
      xis(1,2)=0.10095637888136695d0
      xis(2,2)=0.19431347630238027d0
      x(3)=0.287872465497892d0
      y(1,3)=0.8660895096049299d0
      y(2,3)=0.43082996126620837d0
      aa(1,3)=0.8714389298058461d0
      aa(2,3)=0.687872465497892d0
      aa(3,3)=1.6059515123802017d0
      aa(4,3)=0.022725735958942173d0
      aa(5,3)=0.8705136079468813d0
      om(3)=0.0020602214579271156d0
      omc(3)=2.d-3
      u(1,3)=0.7645798605925731d0
      u(2,3)=0.5443923364577588d0
      xis(1,3)=0.19726982530970993d0
      xis(2,3)=0.20377719581755893d0
      x(4)=0.32709881185657014d0
      y(1,4)=0.6441443660315262d0
      y(2,4)=0.3876646976040951d0
      aa(1,4)=1.1344570641095755d0
      aa(2,4)=0.7270988118565702d0
      aa(3,4)=1.6021682148559586d0
      aa(4,4)=0.028318485425652004d0
      aa(5,4)=0.959640121087864d0
      om(4)=0.0021173350181017173d0
      omc(4)=2.d-3
      u(1,4)=0.8489522050841385d0
      u(2,4)=0.5314412116188512d0
      xis(1,4)=0.24499828344808094d0
      xis(2,4)=0.21920920837789823d0
      sig=1.0350918533367846d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
c  freq**4: glibc and crlibm pow differ in delta3 output
      x(1)=0.049886212298939164d0
      y(1,1)=0.736332511061752d0
      y(2,1)=0.4923471284829303d0
      aa(1,1)=0.8985336222240058d0
      aa(2,1)=0.4498862122989392d0
      aa(3,1)=1.6033967006829841d0
      aa(4,1)=0.02864438091914321d0
      aa(5,1)=0.8621875891789889d0
      om(1)=0.002023497572592521d0
      omc(1)=2.d-3
      u(1,1)=0.8513369662115595d0
      u(2,1)=0.43908278898148323d0
      xis(1,1)=0.2686129906983298d0
      xis(2,1)=0.1596655825006934d0
      x(2)=0.11017961314857254d0
      y(1,2)=0.7934036641401128d0
      y(2,2)=0.51323065203558d0
      aa(1,2)=1.1364484391096792d0
      aa(2,2)=0.5101796131485725d0
      aa(3,2)=1.6232481567128023d0
      aa(4,2)=0.027719636406135353d0
      aa(5,2)=0.812142234479456d0
      om(2)=0.0021727427798891963d0
      omc(2)=2.d-3
      u(1,2)=0.7047394752038103d0
      u(2,2)=0.5587500085136206d0
      xis(1,2)=0.2458580279468031d0
      xis(2,2)=0.18212082790208398d0
      x(3)=0.24747098044066754d0
      y(1,3)=0.34836812638396564d0
      y(2,3)=0.6087288124344012d0
      aa(1,3)=0.6619127343920035d0
      aa(2,3)=0.6474709804406675d0
      aa(3,3)=1.6230047607995715d0
      aa(4,3)=0.025621522118375636d0
      aa(5,3)=0.8980413157634827d0
      om(3)=0.002086432438944734d0
      omc(3)=2.d-3
      u(1,3)=0.3981616348905069d0
      u(2,3)=0.33930231037707076d0
      xis(1,3)=0.22059063855260203d0
      xis(2,3)=0.2676855425888626d0
      x(4)=0.3198080760436836d0
      y(1,4)=1.0781131830594468d0
      y(2,4)=0.42013743697360034d0
      aa(1,4)=1.1145367105194186d0
      aa(2,4)=0.7198080760436836d0
      aa(3,4)=1.602997141576532d0
      aa(4,4)=0.022490231210508808d0
      aa(5,4)=0.9530263093453433d0
      om(4)=0.0021447953324066466d0
      omc(4)=2.d-3
      u(1,4)=0.7746324092665853d0
      u(2,4)=0.5990322941361018d0
      xis(1,4)=0.2957657440316507d0
      xis(2,4)=0.10160913141827597d0
      sig=1.0269125616665968d0
      call dltsm(iout,nn,x,y,aa,om,omc,u,xis,sig)
      return
      end
c  gm1ker: xlim = epsufl**(1/(1+el)) with a point at the crlibm value
      subroutine gmksw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=14)
      dimension x(nn),y(3,nn),aa(5,nn),sc(4),xr(nn),wr(nn),csr(50)
      common/rhsdat/ el,ell,alb,els,el1
      common/worksp/ wrk(8,100)
      common/csumma/ cs(50)
      common/varcon/ ivarf,npvarf,k
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      epsprc=1.d-13
      epsufl=1.d-37
      epsofl=1.d0/epsufl
      eprufl=sqrt(epsufl)
      idsgkr=31
c  case 1
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      k=2
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=2.3089180630041888d-5
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 2
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=2
      npvarf=0
      k=2
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=2.3089180630041888d-5
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 3
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=6.9799999999999995d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      k=2
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=0.01d0
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 4
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=1.d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      k=7
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=0.01d0
      y(1,5)=0.d0
      aa(2,8)=0.d0
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 5
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=2.d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=2
      npvarf=0
      k=3
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=0.01d0
      y(1,5)=0.d0
      aa(2,8)=0.d0
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 6
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=0.d0
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      k=2
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=0.01d0
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
c  case 7: el just above the single-precision 1.e-6
      do j=1,50
        cs(j)=dble(j)*0.37d0
      end do
      el=1.d-6
      ell=el*(el+1.d0)
      els=sqrt(ell)
      alb=1.d0
      el1=el-1.d0
      ivarf=1
      npvarf=0
      k=2
      sig=2.5d0
      do n=1,nn
        x(n)=0.05d0+0.04d0*dble(n-2)+0.001d0*dble(n-2)**2
        y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
        y(2,n)=1.1d0+0.4d0*x(n)
        y(3,n)=0.3d0-0.1d0*x(n)
        aa(1,n)=1.d0+0.2d0*x(n)
        aa(2,n)=0.8d0+0.1d0*x(n)
        aa(3,n)=0.6d0+0.05d0*dble(n)
        aa(4,n)=-0.4d0+0.2d0*x(n)
        aa(5,n)=0.9d0+0.3d0*x(n)**2
      end do
      x(1)=0.d0
      x(2)=0.01d0
      call orec(iout,'GK_X',x,nn)
      call orec(iout,'GK_Y',y,3*nn)
      call orec(iout,'GK_AA',aa,5*nn)
      call orec(iout,'GK_CS',cs,50)
      sc(1)=el
      sc(2)=ivarf
      sc(3)=k
      sc(4)=sig
      call orec(iout,'GK_IN',sc,4)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='replace')
      call gm1ker(idsgkr,x,y,aa,el,sig,3,5,nn,0)
      sc(1)=k
      call orec(iout,'GK_K',sc,1)
      close(idsgkr)
      open(idsgkr,file='gm1ker_tmp.bin',form='unformatted',
     *  status='old')
      read(idsgkr) csr,nrd,(xr(n),wr(n),n=1,nn)
      close(idsgkr,status='delete')
      sc(1)=nrd
      call orec(iout,'GK_NRD',sc,1)
      call orec(iout,'GK_CSR',csr,50)
      call orec(iout,'GK_XR',xr,nn)
      call orec(iout,'GK_W',wr,nn)
      return
      end
c  uhx: rhskdbh and bckdbh through nrk (pow sites x**3., x**6., ...)
c  surface x(nn) chosen so that x**4. differs from x*x*x*x; aa(5,n)
c  scaled so that the x**6. term of B dominates
      subroutine uhxsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=24)
      dimension x(nn),u(2,20001),aa(5,nn),om(nn),xm(4),sc(4)
      common/csumma/ cs(50)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      xm(1)=0.8539831890636832d0
      scl1=1.0d0
      xm(2)=0.9046369318146481d0
      scl2=10.0d0
      xm(3)=0.9191110903274389d0
      scl3=40.0d0
      xm(4)=0.9440689342223121d0
      scl4=10.0d0
      do im=1,4
        scl=scl1
        if(im.eq.2) scl=scl2
        if(im.eq.3) scl=scl3
        if(im.eq.4) scl=scl4
        do j=1,50
          cs(j)=0.d0
        end do
        cs(2)=1.989d33
        cs(3)=6.96d10
        do n=1,nn
          x(n)=dble(n-1)/dble(nn-1)*xm(im)
          aa(1,n)=5.d0*(1.d0-0.8d0*x(n)**2)
          aa(2,n)=0.7d0+0.1d0*x(n)
          aa(3,n)=1.6d0
          aa(4,n)=0.1d0*x(n)
          aa(5,n)=scl*(0.9d0+0.2d0*x(n)**2)
          om(n)=1.d-3*(1.d0+0.2d0*x(n)**2+0.05d0*x(n)**3)
        end do
        do n=1,2*nn
          u(n,1)=0.d0
        end do
        call orec(iout,'UH_X',x,nn)
        call orec(iout,'UH_AA',aa,5*nn)
        call orec(iout,'UH_OM',om,nn)
        call uhx(x,u,aa,om,5,nn)
        call orec(iout,'UH_U',u,2*nn)
      end do
      return
      end
c  sph: rhskdbsph and bckdbsph through nrk (x**3., x**2., freq**2.)
c  surface scale chosen so that x**2. differs from x*x at a mesh point
      subroutine sphsw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=24)
      dimension x(nn),y(2,20001),aa(5,nn),om(nn),xis(2,20001),xm(6)
      common/csumma/ cs(50)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      xm(1)=0.8733912436658161d0
      xm(2)=0.8008501913931909d0
      xm(3)=0.8266468261292665d0
      xm(4)=0.8660080263701885d0
      xm(5)=0.8450707037686612d0
      xm(6)=0.8786559386865078d0
      do im=1,6
        do j=1,50
          cs(j)=0.d0
        end do
        cs(2)=1.989d33
        cs(3)=6.96d10
        el=2.d0
        sig=1.7d0
        do n=1,nn
          x(n)=dble(n-1)/dble(nn-1)*xm(im)
          aa(1,n)=5.d0*(1.d0-0.8d0*x(n)**2)
          aa(2,n)=0.7d0+0.1d0*x(n)
          aa(3,n)=1.6d0
          aa(4,n)=0.3d0*x(n)+0.05d0
          aa(5,n)=0.9d0+0.2d0*x(n)**2
          om(n)=1.d-3*(1.d0+0.2d0*x(n)**2+0.05d0*x(n)**3)
          y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
          y(2,n)=1.1d0+0.4d0*x(n)
          xis(1,n)=0.d0
          xis(2,n)=0.d0
        end do
        call orec(iout,'SPH_X',x,nn)
        call orec(iout,'SPH_Y',y,2*nn)
        call orec(iout,'SPH_AA',aa,5*nn)
        call orec(iout,'SPH_OM',om,nn)
        call sph(x,y,xis,aa,om,el,sig,2,5,nn)
        call orec(iout,'SPH_XIS',xis,2*nn)
      end do
      return
      end
c  bckdbh and bckdbsph called directly (x2**4. at a bad surface x)
      subroutine bcsw(iout)
      implicit double precision(a-h,o-z)
      dimension aq(20,3),y1(2),y2(2),zk(1),ap(1),g(3),gd(3,3),r(12)
      dimension x2s(3),gdh(2,2),rin(7)
      common/nnpts/ nn1
      common/csumma/ cs(50)
      do j=1,50
        cs(j)=0.d0
      end do
      cs(2)=1.989d33
      cs(3)=6.96d10
      nn1=3
      x2s(1)=0.9790655539176396d0
      x2s(2)=0.8884683043318401d0
      x2s(3)=0.8215091332840975d0
      do k=1,3
        do n=1,3
          do i=1,20
            aq(i,n)=0.3d0+0.07d0*dble(i)+0.11d0*dble(n)+0.01d0*dble(k)
          end do
        end do
        x1=0.04d0*dble(k)
        x2=x2s(k)
        y1(1)=0.4d0
        y1(2)=0.6d0
        y2(1)=0.5d0
        y2(2)=0.7d0
        zk(1)=1.d0
        do i=1,12
          r(i)=0.d0
        end do
        call orec(iout,'BC_AQ',aq,60)
        rin(1)=x1
        rin(2)=x2
        rin(3)=y1(1)
        rin(4)=y1(2)
        rin(5)=y2(1)
        rin(6)=y2(2)
        rin(7)=zk(1)
        call orec(iout,'BC_IN',rin,7)
        call bckdbh(x1,x2,y1,y2,zk,ap,aq,g,gdh,2,2,1)
        r(1)=g(1)
        r(2)=g(2)
        r(3)=gdh(1,1)
        r(4)=gdh(2,1)
        r(5)=gdh(1,2)
        r(6)=gdh(2,2)
        call orec(iout,'BC_H',r,6)
        call bckdbsph(x1,x2,y1,y2,zk,ap,aq,g,gd,3,3,1)
        do j=1,3
          do i=1,3
            r(3*(j-1)+i)=gd(i,j)
          end do
        end do
        call orec(iout,'BC_S',r,9)
        call orec(iout,'BC_SG',g,3)
      end do
      return
      end
c  delta3 NaN rows (#1301): mode 1 has oms2 = NaN (cs(2) = cs(3) = 0)
c  and a NaN with another payload in om(2), so the final product of
c  delta3.d.f:126 has two NaN operands and the destination register
c  (oms2, delta3.d.o +0xe6f) decides the bits. Mode 2 has y(1,3) and
c  y(2,3) NaN with different payloads, so t1int + t2int + t3int and t4int
c  are both NaN at the last sum (delta3.d.o +0xde5, destination t4int).
      subroutine dltsq(iout,mode)
      implicit double precision(a-h,o-z)
      parameter(nn=4)
      dimension x(nn),y(2,nn),aa(5,nn),om(nn),u(2,nn)
      dimension d3(20001),d3as(20001),sc(8)
      integer*8 ib1,ib2
      double precision pa,pb
      equivalence (ib1,pa),(ib2,pb)
      data ib1/Z'7FF8000000001111'/, ib2/Z'7FF8000000002222'/
      common/csumma/ cs(50)
      common/crot_split/ beta, split(1)
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=98
      istder=98
      do j=1,50
        cs(j)=0.d0
      end do
      cs(2)=1.989d33
      cs(3)=6.96d10
      cs(20)=2.2d0
      beta=0.7d0
      el=2.d0
      x(1)=0.024586681790030616d0
      y(1,1)=1.0234424887334301d0
      y(2,1)=0.30768239082235815d0
      aa(1,1)=1.1424192845724428d0
      aa(2,1)=0.4245866817900306d0
      aa(3,1)=1.6024586681790032d0
      aa(4,1)=0.010120900984288845d0
      aa(5,1)=0.8018135147643327d0
      om(1)=0.0020147520090740187d0
      u(1,1)=0.5014236644101955d0
      u(2,1)=0.5200728634542514d0
      x(2)=0.10105622957377997d0
      y(1,2)=1.0044383040004567d0
      y(2,2)=0.3489068613396755d0
      aa(1,2)=0.9804036519718743d0
      aa(2,2)=0.5010562295737799d0
      aa(3,2)=1.610105622957378d0
      aa(4,2)=0.012042472307133704d0
      aa(5,2)=0.8306370846070056d0
      om(2)=0.002060633737744268d0
      u(1,2)=0.6915440316285856d0
      u(2,2)=0.5910770194604227d0
      x(3)=0.16370061824963064d0
      y(1,3)=0.43770359198212955d0
      y(2,3)=0.4176633048941132d0
      aa(1,3)=0.8649533711352203d0
      aa(2,3)=0.5637006182496307d0
      aa(3,3)=1.6163700618249632d0
      aa(4,3)=0.015359578483062263d0
      aa(5,3)=0.880393677245934d0
      om(3)=0.0020982203709497783d0
      u(1,3)=0.885526544349992d0
      u(2,3)=0.3288036570251123d0
      x(4)=0.29803817848906833d0
      y(1,4)=0.3806198180842482d0
      y(2,4)=0.314052698767004d0
      aa(1,4)=0.6611630484497061d0
      aa(2,4)=0.6980381784890684d0
      aa(3,4)=1.629803817848907d0
      aa(4,4)=0.027765351167416352d0
      aa(5,4)=1.0664802675112453d0
      om(4)=0.002178822907093441d0
      u(1,4)=0.869180737186923d0
      u(2,4)=0.4228428064739862d0
      sig=1.063925589956974d0
      if(mode.eq.1) then
        cs(2)=0.d0
        cs(3)=0.d0
        om(2)=pb
      else
        y(1,3)=pa
        y(2,3)=pb
      end if
      call orec(iout,'DN_X',x,nn)
      call orec(iout,'DN_Y',y,2*nn)
      call orec(iout,'DN_AA',aa,5*nn)
      call orec(iout,'DN_OM',om,nn)
      call orec(iout,'DN_U',u,2*nn)
      sc(1)=sig
      sc(2)=cs(2)
      sc(3)=cs(3)
      call orec(iout,'DN_SIG',sc,3)
      call delta3(x,y,d3,d3as,u,aa,om,sig,2,5,nn,el)
      call orec(iout,'DN_D3',d3,nn)
      sc(1)=d3as(nn)
      call orec(iout,'DN_D3A',sc,1)
      cs(2)=1.989d33
      cs(3)=6.96d10
      return
      end
c  nrk and nrkm det = log10(err) sites (nrk.d.f:258,420,497 and
c  nrkm.d.f:335,536,669) on y''=-ak*y, y(0)=a1, y(xe)=cr (and an
c  initial-value version, km=2, which skips the final boundary)
      subroutine rhsl(x,y,zk,ap,aq,f,fd,h,hd,ifd,n)
      implicit double precision(a-h,o-z)
      dimension y(*),f(*),fd(ifd,*),h(*),hd(ifd,*),zk(1),ap(*),aq(*)
      common/nrkc/ ak,a1,a2,cr,bsc,nnn,kmm
      f(1)=y(2)
      f(2)=-ak*y(1)
      fd(1,1)=0.d0
      fd(1,2)=1.d0
      fd(2,1)=-ak
      fd(2,2)=0.d0
      return
      end
      subroutine bcl(x1,x2,y1,y2,zk,ap,aq,g,gd,ig,id,n)
      implicit double precision(a-h,o-z)
      dimension y1(*),y2(*),g(*),gd(ig,*),zk(1),ap(*),aq(*)
      common/nrkc/ ak,a1,a2,cr,bsc,nnn,kmm
      g(1)=bsc*(y1(1)-a1)
      g(2)=y2(1)-cr
      gd(1,1)=bsc
      gd(1,2)=0.d0
      gd(2,1)=1.d0
      gd(2,2)=0.d0
      return
      end
      subroutine rhsm(x,y,zk,ap,aq,f,fd,h,d,in,i,nu)
      implicit double precision(a-h,o-z)
      dimension y(*),f(*),fd(in,*),h(*),d(*),zk(1),ap(*),aq(*)
      common/nrkc/ ak,a1,a2,cr,bsc,nnn,kmm
      f(1)=y(2)
      f(2)=-ak*y(1)
      fd(1,1)=0.d0
      fd(1,2)=1.d0
      fd(2,1)=-ak
      fd(2,2)=0.d0
      return
      end
      subroutine bcm(x1,x2,y1,y2,zk1,zk2,ap,aq,g,gs,ia,i,km,ii,kk,
     *  nn,nu)
      implicit double precision(a-h,o-z)
      dimension y1(*),y2(*),g(*),gs(ia,*),zk1(1),zk2(1),ap(*),aq(*)
      common/nrkc/ ak,a1,a2,cr,bsc,nnn,kmm
      if(nu.eq.1) then
        km=kmm
        ii=2
        kk=0
        nn=nnn
        g(1)=bsc*(y1(1)-a1)
        gs(1,1)=bsc
        if(kmm.eq.2) then
          g(2)=bsc*(y1(2)-a2)
          gs(2,2)=bsc
        end if
      else
        g(1)=y2(1)-cr
        gs(1,1)=1.d0
      end if
      return
      end
c  nrke called directly (#1301): the workspace is divided as in
c  nrk.d.f:60-98, and iw is the print unit
      subroutine nrkdir(x,y,zk,ap,aq,rhs,bc,ii,kk,ka,kb,ki,nn,id,ucy,
     .  ea,det,v)
      implicit double precision (a-h,o-z)
      integer v
      dimension x(nn),y(id,nn),zk(kk+1),ea(id,1,3),ap(1),aq(1),v(ii)
      dimension w(2000)
      external rhs,bc
      common/cstdio/ istdin, istdou, istdpr, istder
      do i=1,2000
        w(i)=0.d0
      end do
      ik=ii+kk
      ik1=ik+1
      ikka1=ik-ka+1
      ip=ii*ikka1
      ipn=ip*nn
      iiik=ii*ik
      iiik1=ii+ik1
      kid=ki
      if(ki.le.0)kid=1
      lq=1
      lf=lq+ip
      lh=lf+ii+ii
      lfd=lh+kid
      lhd=lfd+iiik+iiik
      lg=lhd+ki*ik1
      lgp=lg+ik1
      la=lgp+2*ik1*ik1
      ld=la+ii*iiik1
      lp=ld+iiik+ii
      iw=istdou
      call nrke(x,y,zk,ap,aq,rhs,bc,ii,kk,ka,kb,ki,nn,id,ucy,ea,det,v
     .,w(lf),w(lfd),w(lg),w(lg),w(lgp),w(lgp),w(lp),w(la),w(ld),w(lh)
     .,w(lhd),w(lq),w(lp),w(lg),ik,ik1,ikka1,iiik1,ip,ipn,iw,kid)
      return
      end
      subroutine nrksw(iout)
      implicit double precision(a-h,o-z)
      integer v(8)
      dimension x(20),y(4,20),zk(1),ea(4,1,3),ap(1),aq(1),rin(6),rea(6)
      common/nrkc/ ak,a1,a2,cr,bsc,nnn,kmm
      common/nrmchk/ nrkwsp,ncfac,irsdif
      common/cstdio/ istdin, istdou, istdpr, istder
      external rhsl,bcl,rhsm,bcm
      zk(1)=0.d0
      ucy=1.d0
      do ic=1,36
        c=dble(ic)
        ak=0.5d0+0.3d0*c
        xe=0.3d0+0.1d0*c
        a1=0.4d0+0.07d0*c
        a2=0.9d0-0.05d0*c
        cr=1.1d0-0.06d0*c
        bsc=0.37d0+0.113d0*c
        kmm=1
        if(ic.gt.16) kmm=2
        nn=4+mod(ic,3)
        nnn=nn
        do n=1,nn
          x(n)=xe*dble(n-1)/dble(nn-1)
          y(1,n)=0.d0
          y(2,n)=0.d0
          y(3,n)=0.d0
          y(4,n)=0.d0
        end do
        rin(1)=ak
        rin(2)=a1
        rin(3)=a2
        rin(4)=cr
        rin(5)=dble(kmm)
        rin(6)=bsc
        call orec(iout,'NK_IN',rin,6)
        call orec(iout,'NK_X',x,nn)
        if(ic.le.16) then
          v(1)=1
          v(2)=2
          call nrk(x,y,zk,ap,aq,rhsl,bcl,2,0,1,1,0,nn,4,ucy,ea,det,v)
          call orec(iout,'NK_DET',det,1)
          do j=1,3
            do i=1,2
              rea(i+2*(j-1))=ea(i,1,j)
            end do
          end do
          call orec(iout,'NK_EA',rea,6)
          call orec(iout,'NK_Y',y,4*nn)
          do n=1,nn
            y(1,n)=0.d0
            y(2,n)=0.d0
            y(3,n)=0.d0
            y(4,n)=0.d0
          end do
c  the same problem through nrke with the workspace split of nrk.d.f:60-98
          v(1)=1
          v(2)=2
          call nrkdir(x,y,zk,ap,aq,rhsl,bcl,2,0,1,1,0,nn,4,ucy,ea,det,v)
          call orec(iout,'NE_DET',det,1)
          do j=1,3
            do i=1,2
              rea(i+2*(j-1))=ea(i,1,j)
            end do
          end do
          call orec(iout,'NE_EA',rea,6)
          call orec(iout,'NE_Y',y,4*nn)
          do n=1,nn
            y(1,n)=0.d0
            y(2,n)=0.d0
            y(3,n)=0.d0
            y(4,n)=0.d0
          end do
        end if
        v(1)=1
        v(2)=2
        nrkwsp=0
        ncfac=0
        irsdif=0
        call nrkm(x,y,zk,ap,aq,rhsm,bcm,2,0,1,0,nn,4,ucy,ea,det,v)
        call orec(iout,'NM_DET',det,1)
        call orec(iout,'NM_Y',y,4*nn)
      end do
      return
      end
c  direct calls of small routines (#1301): zero, store, notwin, notwni,
c  length, strcompr, intgpt, leqsd, leqdet, anldet, trnmod, rsnfit and
c  signw_pg. Special values: +NaN with payload, -NaN, +Inf, -0.
      subroutine dirsw(iout)
      implicit double precision(a-h,o-z)
      logical notwin, notwni, lg
      external notwin, notwni
      integer*8 ib(4)
      double precision pn(4)
      equivalence (ib,pn)
      data ib/Z'7FF8000000001234',Z'FFF8000000000000',
     *  Z'7FF0000000000000',Z'8000000000000000'/
      dimension a(8),b(8),sc(120),v(10)
      integer*4 kw(8)
      character*100 str
      character*100 strcompr
      integer length, intgpt
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      istdou=98
c  zero
      a(1)=pn(1)
      a(2)=pn(2)
      a(3)=pn(3)
      a(4)=pn(4)
      a(5)=1.5d0
      a(6)=-2.5d0
      a(7)=3.25d0
      a(8)=-7.d0
      call orec(iout,'DR_ZI',a,8)
      call zero(a,5)
      call orec(iout,'DR_ZO',a,8)
c  store
      do i=1,8
        b(i)=100.d0+i
      end do
      a(1)=pn(1)
      a(2)=pn(2)
      a(3)=pn(3)
      a(4)=pn(4)
      a(5)=1.5d0
      a(6)=-2.5d0
      a(7)=3.25d0
      a(8)=-7.d0
      call store(a,b,6)
      call orec(iout,'DR_SO',b,8)
c  notwin on triples drawn from v
      v(1)=0.d0
      v(2)=pn(4)
      v(3)=1.d0
      v(4)=-1.d0
      v(5)=2.5d0
      v(6)=pn(1)
      v(7)=pn(3)
      v(8)=-pn(3)
      v(9)=3.d0
      v(10)=1.d300
      nc=0
      do i1=1,10
        do i2=1,10
          do i3=1,10
            nc=nc+1
            if(mod(nc,7).eq.1.or.i1.ge.6.and.i2.ge.6.or.
     *        i3.eq.6.and.i1.eq.3) then
              lg=notwin(v(i1),v(i2),v(i3))
              sc(1)=v(i1)
              sc(2)=v(i2)
              sc(3)=v(i3)
              sc(4)=0.d0
              if(lg) sc(4)=1.d0
              call orec(iout,'DR_NW',sc,4)
            end if
          end do
        end do
      end do
c  notwni
      kw(1)=-3
      kw(2)=0
      kw(3)=4
      kw(4)=7
      kw(5)=2147483647
      kw(6)=-2147483647
      do i1=1,6
        do i2=1,6
          do i3=1,6
            lg=notwni(kw(i1),kw(i2),kw(i3))
            sc(1)=kw(i1)
            sc(2)=kw(i2)
            sc(3)=kw(i3)
            sc(4)=0.d0
            if(lg) sc(4)=1.d0
            call orec(iout,'DR_NI',sc,4)
          end do
        end do
      end do
c  length and strcompr on blank-padded strings
      do ic=1,6
        str=' '
        if(ic.eq.1) str='ab c  d'
        if(ic.eq.2) str='   '
        if(ic.eq.3) str='abc'
        if(ic.eq.4) str='   x   '
        if(ic.eq.5) str=' 12 34 56 78 90 12 34 56 78 90 12 34 56 78 90'
     *    //' 12 34 56 78 90 12 34 56 78 90 12 34 56 78 90 12 34 56 78'
        if(ic.eq.6) str='a'
        ln=length(str)
        sc(1)=ln
        do i=1,100
          sc(1+i)=ichar(str(i:i))
        end do
        call orec(iout,'DR_LN',sc,101)
        str=strcompr(str)
        do i=1,100
          sc(i)=ichar(str(i:i))
        end do
        call orec(iout,'DR_SC',sc,100)
      end do
c  intgpt
      sc(1)=3.7d0
      sc(2)=-3.7d0
      sc(3)=-3.d0
      sc(4)=3.d0
      sc(5)=-0.5d0
      sc(6)=0.d0
      sc(7)=pn(4)
      sc(8)=-1.d-300
      sc(9)=2147483000.5d0
      sc(10)=-2147483000.5d0
      call orec(iout,'DR_GI',sc,10)
      do i=1,10
        sc(10+i)=intgpt(sc(i))
      end do
      call orec(iout,'DR_GO',sc(11),10)
      call dirsx(iout)
      return
      end
c  second part of the direct calls (see dirsw)
      subroutine dirsx(iout)
      implicit double precision(a-h,o-z)
      logical fulmod
      dimension a(9),b(6),sc(40),ds(4,4),c(4),x(11),y(8,6),aa(10,5)
      dimension ds0(4,4),xs(120)
      common/rhsdat/ el,ell,alb,els,el1,sig,anres,perfac,data(8)
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      istdou=98
c  leqsd and leqdet on 3 x 3 systems with two right-hand sides
      do ic=1,3
        a(1)=2.d0
        a(2)=-3.d0
        a(3)=-2.d0
        a(4)=1.d0
        a(5)=-1.d0
        a(6)=1.d0
        a(7)=-1.d0
        a(8)=2.d0
        a(9)=2.d0
        if(ic.eq.3) a(5)=1.d-17
        b(1)=8.d0
        b(2)=-11.d0
        b(3)=-3.d0
        b(4)=1.d0
        b(5)=0.5d0
        b(6)=-2.d0
        call orec(iout,'DR_LI',a,9)
        call orec(iout,'DR_LB',b,6)
        if(ic.eq.1) call leqsd(a,b,3,2,3,3,det,1,1)
        if(ic.ge.2) call leqdet(a,b,3,2,3,3,det)
        sc(1)=det
        call orec(iout,'DR_LD',sc,1)
        call orec(iout,'DR_LO',a,9)
        call orec(iout,'DR_LX',b,6)
      end do
c  anldet
      do ic=1,3
        do j=1,4
          do i=1,4
            ds(i,j)=0.3d0*i-0.17d0*j+0.05d0*i*j+ic*0.11d0
          end do
        end do
        ds(1,1)=ds(1,1)+1.3d0
        ds(2,2)=ds(2,2)-0.7d0
        ds(3,3)=ds(3,3)+0.9d0
        ds(4,4)=ds(4,4)+2.1d0
        c(1)=1.d0
        c(2)=0.25d0*ic
        c(3)=-0.5d0
        c(4)=0.125d0
        do n=1,6
          do i=1,8
            y(i,n)=0.1d0*i+0.01d0*n*i-0.003d0*ic*n
          end do
        end do
        do n=1,5
          x(n)=0.2d0*n
          do i=1,10
            aa(i,n)=0.5d0+0.07d0*i*n+0.01d0*ic
          end do
        end do
        alb=0.9d0+0.2d0*ic
        els=6.d0
        el=2.d0
        ell=6.d0
        call orec(iout,'DR_AI',ds,16)
        call orec(iout,'DR_AY',y,48)
        call orec(iout,'DR_AA',aa,50)
        sc(1)=alb
        sc(2)=els
        call orec(iout,'DR_AS',sc,2)
        call orec(iout,'DR_AK',c,4)
        call anldet(ds,c,x,y,8,aa,10,5,3)
        call orec(iout,'DR_AO',ds,16)
        call orec(iout,'DR_AC',c,4)
        call orec(iout,'DR_AU',y,48)
      end do
c  trnmod
      nc=0
      do ix0=1,4
       do ixt=1,3
        do ins=0,2,2
         do ir=0,1
          do isf=1,2
            nn=11
            do n=1,nn
              x(n)=0.1d0*(n-1)
            end do
            if(ix0.eq.1) x(1)=0.d0
            if(ix0.eq.2) x(1)=1.d-4
            if(ix0.eq.3) x(1)=1.d-10
            if(ix0.eq.4) x(1)=9.9999999d-10
            if(isf.eq.1) then
              data(7)=-1.d0
            else
              data(7)=0.5d0
            end if
            iriche=ir
            xtr=0.d0
            if(ixt.eq.2) xtr=0.3d0
            if(ixt.eq.3) xtr=0.95d0
            nn0=nn
            call orec(iout,'DR_TX',x,nn0)
            call trnmod(x,nn0,xtr,ins,ntrnct,xtrnc1,ntrns1,
     *        nw1,nibc,nn,fulmod)
            sc(1)=x(1)
            sc(2)=xtr
            sc(3)=ins
            sc(4)=data(7)
            sc(5)=ir
            sc(6)=ntrnct
            sc(7)=xtrnc1
            sc(8)=ntrns1
            sc(9)=nw1
            sc(10)=nibc
            sc(11)=nn
            sc(12)=0.d0
            if(fulmod) sc(12)=1.d0
            call orec(iout,'DR_TR',sc,12)
          end do
         end do
        end do
       end do
      end do
c  rsnfit
      do n=1,110
        xs(n)=0.01d0*n
      end do
      call orec(iout,'DR_RX',xs,110)
      do nnx=30,110,20
      do n=1,nnx
        xs(n)=0.01d0*n
      end do
      do nftrcs=0,1
        do nibc=1,2
          do nfit0=12,28,8
            nftcnt=0
            xfit1=0.4d0+0.01d0*nfit0
            do it=1,4
              nfit=nfit0
              sc(8)=xfit1
              sc(9)=nftcnt
              call rsnfit(xs,nibc,nnx,nev1,nfit,xfit1,xfitst,
     *          nftcnt,nftrcs)
              sc(1)=nfit0
              sc(2)=nibc
              sc(3)=nftrcs
              sc(4)=it
              sc(5)=nfit
              sc(6)=xfit1
              sc(7)=nftcnt
              sc(10)=nnx
              call orec(iout,'DR_RS',sc,10)
            end do
          end do
        end do
      end do
      end do
c  signw_pg
      do ic=1,2
        if(ic.eq.1) then
          sig1=0.5d0
          sig2=30.d0
          iscan=10
        else
          sig1=1.d0
          sig2=100.d0
          iscan=7
        end if
        do isig=1,iscan
          sn=signw_pg(4,sig1,sig2,iscan,isig,icry)
          sc(1)=sig1
          sc(2)=sig2
          sc(3)=iscan
          sc(4)=isig
          sc(5)=sn
          sc(6)=icry
          call orec(iout,'DR_PG',sc,6)
        end do
      end do
      return
      end
c  rotker (#1301): kernel, beta, cs(36) and the splittings for irotkr =
c  1, 11 and 21, radial and nonradial; the record on idsrkr is read back
      subroutine rotksw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=24)
      dimension x(nn),y(2,nn),aa(5,nn),om(nn),sc(8),xr(nn),wr(nn)
      dimension csr(50)
      common/csumma/ cs(50)
      common/comgrp/ isprtp, irotcp, omgrtp(nn)
      common/crot_split/ beta, split(4)
      common/coutpt/ nout,nprcen,iper,irotkr,nprtk1,igm1kr,npgmkr,
     *  nfmode,nfmesh,ispcpr,npout,nobs_stmx,nfmscn
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=98
      istder=98
      idsrkr=32
      call openfs(idsrkr,'rotker_tmp.bin','u','u')
      call close_file(idsrkr)
      xm=0.8450707037686612d0
      do ic=1,6
        do j=1,50
          cs(j)=0.d0
        end do
        cs(2)=1.989d33
        cs(3)=6.96d10
        cs(19)=0.31d0*ic
        cs(20)=2.2d0
        el=2.d0
        if(ic.ge.4) el=0.d0
        sig=1.7d0
        irotkr=1
        if(mod(ic-1,3).eq.1) irotkr=11
        if(mod(ic-1,3).eq.2) irotkr=21
        do n=1,nn
          x(n)=dble(n-1)/dble(nn-1)*xm
          aa(1,n)=5.d0*(1.d0-0.8d0*x(n)**2)
          aa(2,n)=0.7d0+0.1d0*x(n)
          aa(3,n)=1.6d0
          aa(4,n)=0.3d0*x(n)+0.05d0
          aa(5,n)=0.9d0+0.2d0*x(n)**2
          om(n)=1.d-3*(1.d0+0.2d0*x(n)**2+0.05d0*x(n)**3)
c  irotkr = 21 with constant rotation: the dom(nn) = 0 half of delta2
          if(irotkr.eq.21) om(n)=1.7d-3
          omgrtp(n)=om(n)
          y(1,n)=0.8d0+0.3d0*x(n)-0.2d0*x(n)**2
          y(2,n)=1.1d0+0.4d0*x(n)
        end do
        beta=-7.d0
        split(1)=0.d0
        split(2)=0.d0
        split(3)=0.d0
        split(4)=0.d0
        call orec(iout,'RK_X',x,nn)
        call orec(iout,'RK_Y',y,2*nn)
        call orec(iout,'RK_AA',aa,5*nn)
        call orec(iout,'RK_OM',om,nn)
        call orec(iout,'RK_CS',cs,50)
        sc(1)=el
        sc(2)=sig
        sc(3)=irotkr
        sc(4)=beta
        call orec(iout,'RK_IN',sc,4)
        call openf(idsrkr,'u','u')
        rewind(idsrkr)
        endfile(idsrkr)
        rewind(idsrkr)
        call rotker(idsrkr,x,y,aa,el,sig,2,5,nn,0)
        call close_file(idsrkr)
        sc(1)=beta
        sc(2)=split(1)
        sc(3)=split(2)
        sc(4)=split(3)
        sc(5)=split(4)
        call orec(iout,'RK_OUT',sc,5)
        nrd=0
        do n=1,nn
          xr(n)=0.d0
          wr(n)=0.d0
        end do
        do j=1,50
          csr(j)=0.d0
        end do
        if(el.gt.1.d-6) then
          open(idsrkr,file='rotker_tmp.bin',form='unformatted',
     *      status='old')
          read(idsrkr) csr,nrd,(xr(n),wr(n),n=1,nn)
          close(idsrkr)
        end if
        open(idsrkr,file='rotker_tmp.bin',status='unknown')
        close(idsrkr,status='delete')
        sc(1)=nrd
        call orec(iout,'RK_NRD',sc,1)
        call orec(iout,'RK_CSR',csr,50)
        call orec(iout,'RK_XR',xr,nn)
        call orec(iout,'RK_W',wr,nn)
      end do
      return
      end
c  egenv2, lirt, set_rotation, setssm and nrtssl (#1301)
      subroutine rhsd(x,y,zk,ap,aq,f,fd,h,hd,ii,n,ic)
      implicit double precision(a-h,o-z)
      dimension y(*),zk(1),ap(1),aq(1),f(*),fd(*),h(*),hd(*)
      f(1)=y(2)*x+0.3d0*x
      f(2)=-0.7d0*y(1)+x*x
      return
      end
      subroutine bcd
      return
      end
      subroutine dirsy(iout)
      implicit double precision(a-h,o-z)
      dimension a(2,2),xe(2,2),al(2),sc(40),am(4,12)
      dimension zi(14),yi(28),yo(2),zl(12),cs(50),ssmod(6),ss(5)
      dimension xs(12),xr(8),om(8),omgrt(12),zz(14)
      common/comgrp/ isprtp, irotcp, omgrt
      integer*4 icsm(100),iss(2)
      equivalence (cs(1),icsm(1))
      external rhsd, bcd
      common/work/ w(20000)
      dimension xn(10),yn(2,10),zk(1),ap(1),aq(1)
      character*40 fname
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      istder=98
      istdou=98
c  egenv2: complex, distinct real, repeated, diagonal and triangular
      data am/1.d0,2.d0,3.d0,4.d0,
     *  1.d0,-2.d0,2.d0,1.d0,
     *  2.d0,1.d-12,3.d-12,2.d0,
     *  3.d0,0.d0,0.d0,3.d0,
     *  3.d0,0.d0,1.d0,3.d0,
     *  1.d0,2.d0,0.d0,5.d0,
     *  1.d0,1.d-11,0.d0,4.d0,
     *  0.d0,1.d0,1.d0,0.d0,
     *  1.d0,0.5d0,0.5d0,0.25d0,
     *  -1.d0,1.d-6,1.d-6,-1.00000001d0,
     *  2.d0,0.d0,0.d0,2.d0,
     *  0.d0,0.d0,0.d0,0.d0/
      do ic=1,12
        a(1,1)=am(1,ic)
        a(2,1)=am(2,ic)
        a(1,2)=am(3,ic)
        a(2,2)=am(4,ic)
        do j=1,2
          do i=1,2
            xe(i,j)=999.d0
          end do
          al(j)=999.d0
        end do
        call orec(iout,'ER_A',a,4)
        call egenv2(a,xe,al,i)
        call orec(iout,'ER_X',xe,4)
        call orec(iout,'ER_L',al,2)
        sc(1)=i
        call orec(iout,'ER_I',sc,1)
      end do
c  lirt on a smooth mesh, a mesh with a jump in spacing, a mesh of three
c  points, a descending mesh and a mesh of one point
      icall=0
      do im=1,5
        nt=12
        if(im.eq.3) nt=3
        if(im.eq.5) nt=1
        do n=1,nt
          zi(n)=0.2d0*(n-1)+0.03d0*sin(1.d0*n)
          if(im.eq.2.and.n.gt.5) zi(n)=zi(5)+0.04d0*(n-5)**3
          if(im.eq.4) zi(n)=2.4d0-0.2d0*(n-1)-0.03d0*sin(1.d0*n)
        end do
        do i=1,2*nt
          yi(i)=cos(0.31d0*i)+0.25d0
        end do
        call orec(iout,'LT_Z',zi,nt)
        call orec(iout,'LT_Y',yi,2*nt)
        do ic=1,12
          z=zi(1)-0.15d0+0.21d0*(ic-1)
          if(ic.eq.4) z=zi(min(3,nt))
          if(ic.eq.5) z=zi(nt)
          if(ic.eq.12) z=zi(nt)+0.3d0
          l=1
          if(ic.ge.3.and.ic.ne.5.and.ic.ne.6) l=ic
          yo(1)=-5.d0
          yo(2)=-6.d0
          call lirt(z,zi,yo,yi,2,2,nt,l,inter)
          sc(1)=z
          sc(2)=l
          sc(3)=nt
          sc(4)=inter
          call orec(iout,'LT_C',sc,4)
          call orec(iout,'LT_O',yo,2)
        end do
      end do
c  lirt error exit: zi(nt) = zi(1) returns inter = -1 after n has been
c  reassigned at lirt.d.f:64-65, and the saved n then starts the next
c  search (lirt.d.f:39, 174-175). Mesh 1 is ascending and mesh 2 has
c  equal end points.
      nt=10
      do n=1,nt
        zi(n)=0.2d0*(n-1)+0.03d0*sin(1.d0*n)
      end do
      do i=1,2*nt
        yi(i)=cos(0.31d0*i)+0.25d0
      end do
      call orec(iout,'LU_Z',zi,nt)
      call orec(iout,'LU_Y',yi,2*nt)
      do n=1,nt
        zz(n)=0.3d0
      end do
      call orec(iout,'LU_ZZ',zz,nt)
      do ic=1,5
        l=1
        im=1
        z=zi(9)-0.01d0
        if(ic.eq.2) then
          im=2
          l=2
          z=0.31d0
        else if(ic.eq.3.or.ic.eq.5) then
          l=2
          z=zi(3)+0.01d0
        else if(ic.eq.4) then
          im=2
          z=0.31d0
        end if
        yo(1)=-5.d0
        yo(2)=-6.d0
        if(im.eq.1) then
          call lirt(z,zi,yo,yi,2,2,nt,l,inter)
        else
          call lirt(z,zz,yo,yi,2,2,nt,l,inter)
        end if
        sc(1)=z
        sc(2)=l
        sc(3)=nt
        sc(4)=inter
        sc(5)=im
        call orec(iout,'LU_C',sc,5)
        call orec(iout,'LU_O',yo,2)
      end do
c  lirt with -0 mesh values: cubic on the ten-point mesh (label 18
c  starts its sum at +0) and linear on a three-point mesh (label 21 sums
c  two -0 products); both store +0, as does z on a mesh point
      zr0=0.d0
      do ic=1,3
        if(ic.eq.2) then
          nt=3
          zi(1)=0.1d0
          zi(2)=0.4d0
          zi(3)=0.9d0
        end if
        do i=1,2*nt
          yi(i)=-zr0
        end do
        z=0.5d0*(zi(4)+zi(5))
        if(ic.eq.2) z=0.25d0
        if(ic.eq.3) z=zi(2)
        call orec(iout,'LW_Z',zi,nt)
        call orec(iout,'LW_Y',yi,2*nt)
        yo(1)=-5.d0
        yo(2)=-6.d0
        call lirt(z,zi,yo,yi,2,2,nt,1,inter)
        sc(1)=z
        sc(2)=1
        sc(3)=nt
        sc(4)=inter
        sc(5)=ic
        call orec(iout,'LW_C',sc,5)
        call orec(iout,'LW_O',yo,2)
      end do
c  set_rotation: rotation rate read from a file named on unit istdin
      do n=1,8
        xr(n)=0.13d0*(n-1)+0.01d0*sin(1.d0*n)
        om(n)=1.d-3*(1.d0+0.3d0*xr(n)**2)
      end do
      open(95,file='rot_in.txt',status='replace')
      write(95,'(a)') '# rotation'
      do n=1,8
        write(95,'(1p2e25.17)') xr(n),om(n)
      end do
      close(95)
      open(96,file='rot_name.txt',status='replace')
      write(96,'(a)') 'rot_in.txt'
      close(96)
      open(96,file='rot_name.txt',status='old')
      istdin=96
      do n=1,12
        xs(n)=-0.05d0+0.09d0*(n-1)
      end do
      call orec(iout,'SR_XR',xr,8)
      call orec(iout,'SR_OM',om,8)
      call orec(iout,'SR_X',xs,12)
      call set_rotation(xs,12,0)
      call orec(iout,'SR_O',omgrt,12)
      close(96)
      open(95,file='rot_in.txt',status='old')
      close(95,status='delete')
      open(96,file='rot_name.txt',status='old')
      close(96,status='delete')
c  setssm: four calls on one model, then a change in cs(3) of
c  9.99999987e-6 (between the single and double 1e-5) and a new model
      do ic=1,6
        if(ic.le.3) then
          do j=1,50
            cs(j)=0.d0
          end do
          cs(1)=7.d0
          cs(2)=1.989d33
          cs(3)=1.00000999999987d0
          cs(4)=0.5d0
          cs(5)=2.d0
          cs(18)=1.5d0
          cs(19)=2.d0
          cs(20)=3.5d0
          cs(24)=4.25d0
          cs(25)=2.d0
          icsm(77)=11
          icsm(78)=-3
          icsm(79)=5
          icsm(80)=6
          icsm(81)=7
          icsm(82)=8
          icsm(83)=9
          icsm(84)=10
          if(ic.eq.3) cs(3)=1.d0
          if(ic.eq.2) cs(21)=1.25d0
        else
          cs(3)=1.d0
          cs(2)=2.d33
          if(ic.eq.5) cs(27)=0.5d0
          if(ic.eq.6) cs(21)=0.d0
        end if
        do i=1,6
          ssmod(i)=-9.d0
        end do
        call orec(iout,'SS_C',cs,50)
        call setssm(cs,icsm(77),ss,iss,ssmod,irmod)
        call orec(iout,'SS_S',ss,5)
        sc(1)=iss(1)
        sc(2)=iss(2)
        sc(3)=irmod
        call orec(iout,'SS_I',sc,3)
        call orec(iout,'SS_M',ssmod,6)
      end do
c  nrtssl: workspace blocks f, dy/dx, mean f and relative difference
      nn=10
      ii=2
      kk=0
      do n=1,nn
        xn(n)=0.1d0*(n-1)+0.01d0*sin(2.d0*n)
        yn(1,n)=0.4d0+0.3d0*xn(n)-0.1d0*xn(n)**2
        yn(2,n)=1.d0-0.5d0*xn(n)+0.2d0*sin(3.d0*xn(n))
      end do
      do i=1,20000
        w(i)=0.d0
      end do
      call orec(iout,'NT_X',xn,nn)
      call orec(iout,'NT_Y',yn,2*nn)
      call nrtssl(xn,yn,zk,ap,aq,rhsd,bcd,ii,kk,0,nn,2,0,0)
      ik=ii+kk
      nfd=ik*ii
      ifd=1+ii+ii
      ih=ifd+nfd+nfd
      ierr=ih+1+2
      call orec(iout,'NT_W',w(ierr),4*ii*nn)
      return
      end
c  setups_adi (#1301): nnmax is the parameter of adipls.c.d.incl
      subroutine setsw(iout)
      implicit double precision(a-h,o-z)
      include 'adipls.c.d.incl'
      dimension sc(4)
      common/coutpt/ nout,nprcen,iper,irotkr,nprtk1,igm1kr,npgmkr,
     *  nfmode,nfmesh,ispcpr,npout,nobs_stmx,nfmscn
      common/nrmchk/ nnww, ncfac, irsdif
      common/cstdio_in/ istdin_in, istdpr_in
      common/cstdio/ istdin, istdou, istdpr, istder
      istdou=98
      nobs_stmx=-1
      nnww=-1
      istdpr_in=-1
      call setups_adi
      sc(1)=nnmax
      sc(2)=nobs_stmx
      sc(3)=nnww
      sc(4)=istdpr_in
      call orec(iout,'SU_S',sc,4)
      return
      end
c  rdfrqr (#1301): unformatted 50-word and 7-word records and formatted
c  lists read back from files written here (icase = 1, 2, 3, 4, 5)
      subroutine rdfsw(iout)
      implicit double precision(a-h,o-z)
      dimension c1(50),c2(50),c3(50),c7(7),cs(50),sc(8),tl(80)
      character*40 line
      common/cstdio/ istdin, istdou, istdpr, istder
      istdpr=0
      istdou=98
      do j=1,50
        c1(j)=0.37d0*j
        c2(j)=0.37d0*j+0.1d0
        c3(j)=0.41d0*j
      end do
c  c1: x-record (cs(2) <= 1) skipped; c2: frequencies set; c3: derived
      c1(2)=0.5d0
      c2(2)=1.989d33
      c2(3)=6.96d10
      c2(18)=2.d0
      c2(19)=3.d0
      c2(20)=3.1d0
      c2(21)=2.9d0
      c2(24)=0.75d0
      c2(25)=60.d0
      c2(27)=0.0012d0
      c2(37)=0.0013d0
      c3(2)=1.989d33
      c3(3)=6.96d10
      c3(18)=4.d0
      c3(19)=5.d0
      c3(20)=3.3d0
      c3(21)=-1.d0
      c3(24)=0.5d0
      c3(25)=66.d0
      c3(27)=0.d0
      c3(37)=0.d0
      do ic=1,3
        icase=1
        if(ic.eq.2) icase=4
        if(ic.eq.3) icase=5
        ids=60
        open(ids,file='rdf_tmp.bin',form='unformatted',status='replace')
        write(ids) c1
        write(ids) c2
        write(ids) c3
        close(ids)
        call orec(iout,'RF_R1',c1,50)
        call orec(iout,'RF_R2',c2,50)
        call orec(iout,'RF_R3',c3,50)
        open(ids,file='rdf_tmp.bin',form='unformatted',status='old')
        do k=1,3
          do j=1,50
            cs(j)=77.d0
          end do
          call rdfrqr(icase,ids,cs,el,nord,sig,frq,ekin,ierr)
          sc(1)=icase
          sc(2)=ids
          sc(3)=el
          sc(4)=nord
          sc(5)=sig
          sc(6)=frq
          sc(7)=ekin
          sc(8)=ierr
          call orec(iout,'RF_O',sc,8)
          call orec(iout,'RF_CS',cs,50)
        end do
        close(ids,status='delete')
      end do
c  icase = 2: 7-word records
      do j=1,7
        c7(j)=0.7d0*j+0.05d0
      end do
      ids=60
      open(ids,file='rdf_tmp.bin',form='unformatted',status='replace')
      call orec(iout,'RF_C7A',c7,7)
      write(ids) c7
      c7(2)=4.d0
      call orec(iout,'RF_C7B',c7,7)
      write(ids) c7
      close(ids)
      open(ids,file='rdf_tmp.bin',form='unformatted',status='old')
      do k=1,3
        do j=1,50
          cs(j)=77.d0
        end do
        call rdfrqr(2,ids,cs,el,nord,sig,frq,ekin,ierr)
        sc(1)=2
        sc(2)=ids
        sc(3)=el
        sc(4)=nord
        sc(5)=sig
        sc(6)=frq
        sc(7)=ekin
        sc(8)=ierr
        call orec(iout,'RF_O',sc,8)
        call orec(iout,'RF_CS',cs,50)
      end do
      close(ids,status='delete')
c  icase = 3: lists on two different units, the second with a header
c  that has a negative first value
      do ic=1,2
        ids=60+ic
        open(ids,file='rdf_tmp.txt',status='replace')
        write(ids,'(a)') '# observed frequencies'
        if(ic.eq.1) then
          write(ids,'(a)') '3.0  11  1234.5'
          write(ids,'(a)') '4.0  12  2345.75'
        else
          write(ids,'(a)') '-1.0'
          write(ids,'(a)') '5'
          write(ids,'(a)') '2.0  7  999.5'
        end if
        close(ids)
        open(ids,file='rdf_tmp.txt',status='old')
        rewind(ids)
        nl=3
        if(ic.eq.2) nl=4
        do k=1,nl
          read(ids,'(a)') line
          do j=1,40
            tl(j)=ichar(line(j:j))
          end do
          call orec(iout,'RF_T',tl,40)
        end do
        close(ids)
        open(ids,file='rdf_tmp.txt',status='old')
        nk=3
        if(ic.eq.2) nk=2
        do k=1,nk
          do j=1,50
            cs(j)=77.d0
          end do
          call rdfrqr(3,ids,cs,el,nord,sig,frq,ekin,ierr)
          sc(1)=3
          sc(2)=ids
          sc(3)=el
          sc(4)=nord
          sc(5)=sig
          sc(6)=frq
          sc(7)=ekin
          sc(8)=ierr
          call orec(iout,'RF_O',sc,8)
        end do
        close(ids,status='delete')
      end do
      return
      end
c  readml (#1301): AMDL records written here and read back through
c  readml with ifind = 1 and 2, in = 1, 2 and 3, iriche = 0 and 1, and a
c  model that carries g/(g tilde) (data(8) = 25)
      subroutine wrmod(ids,nmod,nn,data,aa1,ivarrd,iout,tag)
      implicit double precision(a-h,o-z)
      dimension data(8),aa1(7,nn),sc(10),pk(7*12)
      character*4 tag
      write(ids) nmod,nn,data,((aa1(i,n),i=1,ivarrd),n=1,nn)
      sc(1)=nmod
      sc(2)=nn
      sc(3)=ivarrd
      call orec(iout,tag//'H',sc,3)
      call orec(iout,tag//'D',data,8)
      k=0
      do n=1,nn
        do i=1,ivarrd
          k=k+1
          pk(k)=aa1(i,n)
        end do
      end do
      call orec(iout,tag//'A',pk,k)
      return
      end
      subroutine rdmsw(iout)
      implicit double precision(a-h,o-z)
      dimension data(8),aa1(7,12),x(12),aa(10,12),sc(10),mlname(4)
      dimension d1(8)
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cstdio/ istdin, istdou, istdpr, istder
      character*5 tag
      istdpr=0
      istdou=98
      ids=70
      ids2=71
c  file A: ivar = 6 (data(8) + 0.1 uses the single-precision 0.1); model 1 has a central point, model 2 has not
      do n=1,9
        aa1(1,n)=0.12d0*(n-1)
        do i=2,7
          aa1(i,n)=0.3d0*i+0.07d0*n+0.01d0*i*n
        end do
      end do
      do i=1,8
        data(i)=0.5d0*i
      end do
      data(1)=1.989d33
      data(2)=6.96d10
      data(7)=-1.d0
c  data(8)+0.1 is just below 10 in double precision and above it with
c  the single-precision 0.1
      data(8)=9.9d0-1.d-14
      aa1(1,9)=0.999d0
      open(ids,file='rdm_a.bin',form='unformatted',status='replace')
      call wrmod(ids,1,9,data,aa1,7,iout,'RM_1')
      do n=1,10
        aa1(1,n)=0.05d0+0.095d0*(n-1)
        do i=2,7
          aa1(i,n)=0.4d0*i-0.05d0*n+0.02d0*i*n
        end do
      end do
      data(1)=1.99d33
      call wrmod(ids,2,10,data,aa1,7,iout,'RM_2')
      close(ids)
c  file B: g/(g tilde) in aa(6,.), ivar = 6, surface value at n = nn
      do n=1,10
        aa1(1,n)=0.1d0*n
        do i=2,7
          aa1(i,n)=0.2d0*i+0.03d0*n
        end do
      end do
      data(7)=1.d0
      data(8)=25.d0
      open(ids2,file='rdm_b.bin',form='unformatted',status='replace')
      call wrmod(ids2,1,10,data,aa1,7,iout,'RM_3')
      close(ids2)
      call openfs(ids,'rdm_a.bin','o','u')
      call close_file(ids)
      call openfs(ids2,'rdm_b.bin','o','u')
      call close_file(ids2)
      idsp=0
      ncall=0
      do ic=1,9
        ifind=1
        xmod=0.d0
        in=1
        iriche=0
        iturpr=0
        idsx=ids
        if(ic.eq.2) iriche=1
        if(ic.eq.3) then
          ifind=2
          xmod=1.d0
          in=2
        end if
        if(ic.eq.4) then
          ifind=2
          xmod=1.d0
          in=3
          iturpr=1
        end if
        if(ic.eq.5) then
          ifind=2
          xmod=2.d0
          in=1
          iriche=1
        end if
        if(ic.eq.6) then
          ifind=2
          xmod=5.d0
        end if
        if(ic.eq.7) then
          ifind=2
          xmod=1.5d0
        end if
        if(ic.eq.8) then
          idsx=ids2
        end if
        if(ic.eq.9) then
          idsx=ids2
          ifind=0
          iturpr=1
        end if
        do i=1,8
          d1(i)=-1.d0
        end do
        do n=1,12
          x(n)=55.d0
          do i=1,10
            aa(i,n)=55.d0
          end do
        end do
        nn=0
        sc(1)=ifind
        sc(2)=xmod
        sc(3)=idsx
        sc(4)=in
        sc(5)=iriche
        sc(6)=iturpr
        call orec(iout,'RM_C',sc,6)
        call readml(ifind,xmod,0,idsx,idsp,in,d1,x,aa,10,nn,0,ivar,
     *    mlname,nwmod,icry)
        sc(1)=icry
        sc(2)=nwmod
        sc(3)=xmod
        sc(4)=iturpr
        sc(5)=ivar
        sc(6)=nn
        call orec(iout,'RM_O',sc,6)
        if(icry.ne.-1) then
          call orec(iout,'RM_X',x,12)
          call orec(iout,'RM_AA',aa,120)
          call orec(iout,'RM_DT',d1,8)
        end if
      end do
      return
      end
c  nrkint family (#1301): a 40-point model, setbcs as sigint calls it
c  (istnrk = 1), then nrkint with every ibcnrk branch (one region,
c  two regions, inner boundary), a reused mesh (initnr = 0), rhsnrm at
c  points of the reduced mesh, and bcnrk and bcnrm called directly
      subroutine nrisw(iout)
      implicit double precision(a-h,o-z)
      parameter(nn=40,iy=8,ncase=10)
      dimension y(iy,nn+1),cs(ncase,8),rec(60),csx(20)
      dimension g(4),gd(4,8),y1(4),y2(4),zk(1),ap(1),aq(1)
      dimension f(4),fd(4,4),hh(1),hd(1)
      common/xarra/ x(nn)
      common/rhsdat/ el,ell,alb,els,el1,sig,anres,perfac,data(8),
     *  aa(10,nn)
      common/bcsdat/ fctsbc, fcttbc, istsbc, ibotbc
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cnrkbc/ cbc(4,4),cavc(4,4),cavs(4,4),isngbt,isngsf,ibcnrk,
     *  nnq1,nnq2,idgnrk,ibotb1
      common/cnrkrh/ imcase,nibcc,nev1c,nfitc,nns,nev11,nev12,
     *  nfit11,nfit12,nns1,iasnc
      common/csexpc/ y11, y13, y21, y23, y31, y33, y41, y43,
     *  yt11, yt13, yt21, yt23, yt31, yt33, yt41, yt43,
     *  yt241, yt243, ytt41, ytt43
      common/cdgsbr/ kdgbcs
      common/nrmchk/ nnww,ncfac,irsdif
      common/cstdio/ istdin, istdou, istdpr, istder
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      common/ccgrav/ cgrav
      common/rotdat/ em, irotsl
      common/sysord/ iisys
      common/coutpt/ nout,nprcen,iper,irotkr,nprtkr,igm1kr,npgmkr,
     *  nfmode,nfmesh,ispcpr,npout,nobs_stmx,nfmscn
c case table: el ii ig nibc nev1 nfit iasn an7
      data (cs(1,j),j=1,8)/2.d0,4,1,2,40,40,1,-1.d0/
      data (cs(2,j),j=1,8)/2.d0,4,1,2,20,30,1,-1.d0/
      data (cs(3,j),j=1,8)/2.d0,4,1,5,5,5,1,-1.d0/
      data (cs(4,j),j=1,8)/0.d0,2,1,2,40,40,1,-1.d0/
      data (cs(5,j),j=1,8)/0.d0,2,1,2,14,25,1,-1.d0/
      data (cs(6,j),j=1,8)/2.d0,4,1,2,12,32,2,-1.d0/
      data (cs(7,j),j=1,8)/2.d0,4,1,2,39,40,1,1.5d0/
      data (cs(8,j),j=1,8)/2.d0,4,1,2,20,30,1,1.5d0/
      data (cs(9,j),j=1,8)/0.d0,2,1,5,5,5,1,-1.d0/
c case 10 repeats case 2 without the nnww reset, after a smaller case 9:
c nrkm keeps the workspace size in common/nrmchk/ and overflows
      data (cs(10,j),j=1,8)/2.d0,4,1,2,20,30,1,-1.d0/
      istdpr=0
      istdou=0
      idgnrk=0
      nnwwin=0
      epsprc=1.d-13
      epsufl=1.d-37
      epsofl=1.d0/epsufl
      eprufl=sqrt(epsufl)
      cgrav=6.67428d-8
      em=0.d0
      irotsl=0
      icow=0
      iturpr=0
      iplneq=0
      iriche=0
      irsevn=0
      fcnorm=0.8d0
      ibotbc=0
      fctsbc=0.3d0
      fcttbc=0.4d0
      istsbc=1
      do n=1,nn
        x(n)=dble(n-1)/dble(nn-1)
        xx=x(n)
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
      call orec(iout,'NI_X',x,nn)
      call orec(iout,'NI_AA',aa,10*nn)
      do ic=1,ncase
        el=cs(ic,1)
        ii=nint(cs(ic,2))
        iisys=ii
        ig=nint(cs(ic,3))
        nibc=nint(cs(ic,4))
        nev1=nint(cs(ic,5))
        nfit=nint(cs(ic,6))
        iasn=nint(cs(ic,7))
        an7=cs(ic,8)
        ell=el*(el+1.d0)
        els=sqrt(ell)
        alb=0.6d0
        el1=el-1.d0
        sig=2.5d0
        perfac=0.d0
        anres=0.d0
        do j=1,8
          data(j)=0.d0
        end do
        data(1)=1.d33
        data(2)=7.d10
        data(3)=1.d0
        data(5)=0.35d0
        data(6)=0.9d0
        data(7)=an7
        do j=1,iy
          do n=1,nn+1
            y(j,n)=0.d0
          end do
        end do
        do i=1,4
          do j=1,4
            cbc(i,j)=0.d0
            cavc(i,j)=0.d0
            cavs(i,j)=0.d0
          end do
        end do
        isngbt=0
        isngsf=0
        ibotb1=0
        y11=0.d0
        y13=0.d0
        y21=0.d0
        y23=0.d0
        y31=0.d0
        y33=0.d0
        y41=0.d0
        y43=0.d0
        yt11=0.d0
        yt13=0.d0
        yt21=0.d0
        yt23=0.d0
        yt31=0.d0
        yt33=0.d0
        yt41=0.d0
        yt43=0.d0
        yt241=0.d0
        yt243=0.d0
        ytt41=0.d0
        ytt43=0.d0
        kdgbcs=0
        if(nibc.eq.nev1.and.irsevn.lt.3) then
          icncbc=2
        else
          icncbc=1
        end if
        istsb1=1
        nd=0
        ny=0
        rec(1)=ic
        rec(2)=nibc
        rec(3)=nev1
        rec(4)=nfit
        rec(5)=iasn
        rec(6)=ii
        rec(7)=el
        rec(8)=an7
        rec(9)=ig
        rec(10)=icncbc
        call orec(iout,'NI_C',rec,10)
        call setbcs(x,y,iy,nn,nibc,icncbc,istsb1,ii,ig,nd,ny,1,1)
        do i=1,4
          do j=1,4
            rec(4*(i-1)+j)=cbc(i,j)
            rec(16+4*(i-1)+j)=cavc(i,j)
            rec(32+4*(i-1)+j)=cavs(i,j)
          end do
        end do
        rec(49)=isngbt
        rec(50)=isngsf
        rec(51)=ibotb1
        rec(52)=istsb1
        rec(53)=ibotbc
        call orec(iout,'NI_CB',rec,53)
        csx(1)=y11
        csx(2)=y13
        csx(3)=y21
        csx(4)=y23
        csx(5)=y31
        csx(6)=y33
        csx(7)=y41
        csx(8)=y43
        csx(9)=yt11
        csx(10)=yt13
        csx(11)=yt21
        csx(12)=yt23
        csx(13)=yt31
        csx(14)=yt33
        csx(15)=yt41
        csx(16)=yt43
        csx(17)=yt241
        csx(18)=yt243
        csx(19)=ytt41
        csx(20)=ytt43
        call orec(iout,'NI_CS',csx,20)
        ncnorm=nibc+fcnorm*(nn-nibc)
        initnr=1
        nw1=1
c sigint.n.d.f:77 resets nnww before every initnr = 1 call when nnwwin = 0
        if(ic.ne.10.and.initnr.eq.1.and.nnwwin.eq.0) nnww=0
        det=0.d0
        ddsol=0.d0
        call nrkint(x,y,iy,nw1,nibc,nn,nev1,iasn,ii,initnr,nfit,
     *    ncnorm,det,ddsol,icry)
        rec(1)=det
        rec(2)=ddsol
        rec(3)=icry
        rec(4)=ncnorm
        rec(5)=ibcnrk
        rec(6)=nnq1
        rec(7)=nnq2
        rec(8)=imcase
        rec(9)=nibcc
        rec(10)=nev1c
        rec(11)=nfitc
        rec(12)=nns
        rec(13)=nev11
        rec(14)=nev12
        rec(15)=nfit11
        rec(16)=nfit12
        rec(17)=nns1
        rec(18)=iasnc
        call orec(iout,'NI_O',rec,18)
        call orec(iout,'NI_Y',y,iy*nn)
        if(icry.eq.0) then
c  second call reuses the mesh (initnr = 0)
          initnr=0
          do j=1,iy
            do n=1,nn+1
              y(j,n)=0.d0
            end do
          end do
          call nrkint(x,y,iy,nw1,nibc,nn,nev1,iasn,ii,initnr,nfit,
     *      ncnorm,det,ddsol,icry)
          rec(1)=det
          rec(2)=ddsol
          rec(3)=icry
          rec(4)=ncnorm
          call orec(iout,'NI_O2',rec,4)
          call orec(iout,'NI_Y2',y,iy*nn)
        end if
c  rhsnrm at three points of the reduced mesh
        y1(1)=0.3d0
        y1(2)=-0.7d0
        y1(3)=1.1d0
        y1(4)=0.4d0
        do ip=1,3
          if(ip.eq.1) n1=1
          if(ip.eq.2) n1=nns1/2
          if(ip.eq.3) n1=nns1
          if(n1.le.nev11) then
            n=nibcc+(n1-1)*iasnc
          else if(n1.le.nfit11) then
            n=nev1c+(n1-nev12)*iasnc
          else
            n=nfitc+(n1-nfit12)*iasnc
          end if
          do i=1,4
            f(i)=55.d0
            do j=1,4
              fd(i,j)=55.d0
            end do
          end do
          iq=1
          call rhsnrm(x(n),y1,zk,ap,aq,f,fd,hh,hd,4,n1,iq)
          rec(1)=n1
          rec(2)=n
          rec(3)=el1
          call orec(iout,'NR_I',rec,3)
          call orec(iout,'NR_F',f,4)
          call orec(iout,'NR_FD',fd,16)
        end do
c  bcnrk and bcnrm directly, with the cbc that setbcs left
        y2(1)=0.45d0
        y2(2)=1.3d0
        y2(3)=-0.2d0
        y2(4)=0.8d0
        do ib=1,2
          ibcnrk=ib
          do iq=1,2
            call nbcsw(iout,'NB_K',1,ib,iq,ii,g,gd,y1,y2,zk,ap,aq)
          end do
        end do
        do iq=1,3
          call nbcsw(iout,'NB_M',2,0,iq,ii,g,gd,y1,y2,zk,ap,aq)
        end do
      end do
      return
      end
      subroutine nbcsw(iout,tag,kind,ib,iq,ii,g,gd,y1,y2,zk,ap,aq)
      implicit double precision(a-h,o-z)
      character*4 tag
      dimension g(4),gd(4,8),y1(4),y2(4),zk(1),ap(1),aq(1),rec(8)
      common/xarra/ x(40)
      do i=1,4
        g(i)=55.d0
        do j=1,8
          gd(i,j)=55.d0
        end do
      end do
      ka=0
      iis=0
      kk=0
      nnb=0
      if(kind.eq.1) then
        call bcnrk(x(2),x(3),y1,y2,zk,zk,ap,aq,g,gd,4,1,ka,iis,kk,nnb,
     *    iq)
      else
        call bcnrm(x(2),x(3),y1,y2,zk,zk,ap,aq,g,gd,4,1,ka,iis,kk,nnb,
     *    iq)
      end if
      rec(1)=ib
      rec(2)=iq
      rec(3)=ka
      rec(4)=iis
      rec(5)=kk
      rec(6)=nnb
      call orec(iout,tag,rec,6)
      call orec(iout,tag//'G',g,4)
      call orec(iout,tag//'D',gd,32)
      return
      end
