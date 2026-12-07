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
      close(iout)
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
