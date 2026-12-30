import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.spatial.distance import cdist

_Z=np.array([
    3,4,5,11,12,13,14,
    19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,
    37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,
    55,56,57,72,73,74,75,76,77,78,79,80,81,82,83
])
_G=np.array([
    1,2,13,1,2,13,14,
    1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,
    1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
])
_EN=np.array([
    .98,1.57,2.04,.93,1.31,1.61,1.90,
    .82,1.,1.36,1.54,1.63,1.66,1.55,1.83,1.88,1.91,
    1.90,1.65,1.81,2.01,2.18,
    .82,.95,1.22,1.33,1.60,2.16,2.20,2.28,2.20,1.93,
    1.69,1.78,1.96,2.05,2.10,
    .79,.89,1.10,1.30,1.50,2.36,1.90,2.20,2.20,2.28,
    2.54,2.,1.62,2.33,2.02
])
_RAD=np.array([
    1.28,.96,.84,1.66,1.41,1.21,1.11,
    2.03,1.76,1.70,1.60,1.53,1.39,1.39,1.32,1.26,1.24,
    1.32,1.22,1.22,1.20,1.19,
    2.20,1.95,1.90,1.75,1.64,1.54,1.46,1.42,1.39,1.45,
    1.44,1.42,1.39,1.39,1.38,
    2.44,2.15,2.07,1.75,1.70,1.62,1.51,1.44,1.41,1.36,
    1.36,1.32,1.45,1.46,1.48
])
_R6=np.array([
    2.16,1.85,1.67,2.42,2.12,1.94,1.80,
    2.78,2.40,2.15,2.01,1.94,2.01,2.05,2.05,2.01,2.09,
    2.13,2.14,2.02,1.93,1.86,
    2.92,2.58,2.30,2.12,2.04,1.99,2.02,2.07,2.26,2.55,
    2.35,2.20,2.09,2.00,1.96,
    3.07,2.75,2.43,2.11,2.04,2.00,1.98,2.03,2.03,2.07,
    2.25,2.42,2.38,2.40,2.43
])
_V=np.array([
    1,2,3,1,2,3,4,
    1,2,3,4,4.7,3.9,3.5,3,2.7,2.3,1.8,2,3,4,4.2,
    1,2,3,4,5,5.5,4.2,3.3,2.5,1.2,2,3,3.7,4.1,4.6,
    1,2,3,4,5,5.7,5.5,4.5,3.8,3.1,2,2,2,3,3.5
])
_H=np.array([
    1,2,3,1,2,3,4,
    1,2,3,4,5,6,6,4,4,3,2,2,3,4,5,
    1,2,3,4,5,6,6,4,4,2,2,3,4,5,6,
    1,2,3,4,5,6,7,6,5,4,3,2,3,4,5
],dtype=float)
_T=np.array([9.,8.,7.,6.,6.,5.,6.])
_AN=np.array([
    [3,0,0,0],[2,1,0,0],[1,2,0,0],[1,1,1,0],
    [0,3,0,0],[0,2,1,0],[0,2,0,1]
],dtype=float)
_W=np.array([.16,.16,.20,1.26,.25,1.40,.24])
_E=52
_M=7*52*52

def _encode(X):
    a=np.searchsorted(_Z,X[:,0])
    b=np.searchsorted(_Z,X[:,1])
    x=X[:,2:5]
    n=np.sum(x==7,axis=1)
    f=np.sum(x==9,axis=1)
    s=np.sum(x==16,axis=1)
    t=np.where(n==3,0,np.where(n==2,1,np.where(n==1,2+f,4+f+2*s)))
    return a,b,t

def _index(a,b,t):
    return (t*_E+a)*_E+b

def _rbf(x):
    return np.exp(-.5*cdist(x,x,'sqeuclidean'))

def _center(k):
    d=k.mean(axis=0)
    w=k-d[None,:]-d[:,None]+d.mean()
    return w/max(np.trace(w)/len(w),1.e-10)

def _chem():
    p=np.searchsorted(np.array([10,18,36,54,86]),_Z)
    x=np.column_stack((_EN/.54,_RAD/.42,_V/1.45,_H/2.1,p/2.8))
    v=np.column_stack((_H/.95,_V/.92,_EN/.85))
    group=_G[:,None]==_G[None,:]
    block=np.where(_G<=2,0,np.where(_G>=13,2,1))
    z=np.column_stack((_G/2.8,p/2.1,block/.8))
    radius=np.column_stack((_R6/.24,_V/1.6,_EN/.68))
    return _center(.27*group+.30*_rbf(x)+.20*_rbf(v)+
                   .11*_rbf(z)+.12*_rbf(radius))

def _anion():
    u=_AN/np.sqrt(np.sum(_AN**2,axis=1))[:,None]
    c=u @ u.T
    d=_T[:,None]-_T[None,:]
    h=np.exp(-.5*(d/1.45)**2)
    i=np.eye(7)
    f=_AN[:,2,None]==_AN[None,:,2]
    return (.22+.27*h+.29*c+.14*i+.08*f,
            .10+.51*h+.21*c+.12*i+.06*f,
            .37+.16*h+.23*c+.12*i+.12*f)

def _profile(z,mask,axis,scaled=False):
    x=np.moveaxis(z,axis,0)
    x=x.reshape(len(x),-1)
    m=np.moveaxis(mask,axis,0).astype(float).reshape(len(x),-1)
    w=(x*x) @ m.T
    k=(x @ x.T)/np.sqrt(np.maximum(w*w.T,1.e-16))
    k=.5*(k+k.T)
    np.fill_diagonal(k,1.)
    v,q=la.eigh(k,check_finite=False)
    k=(q*np.maximum(v,.015)) @ q.T
    s=np.sqrt(np.diag(k))
    k=k/s[:,None]/s[None,:]
    if scaled:
        sd=np.sqrt((x*x).sum(axis=1)/np.maximum(m.sum(axis=1),1))
        f=np.clip((sd/max(sd.mean(),1.e-9))**.55,.65,1.55)
        k=k*f[:,None]*f[None,:]
    return k

def _site(e,side,cy,cl,prior):
    u=e[:,side,:,0].T
    v=e[:,side,:,1].T
    y0=u.mean(axis=1,keepdims=True)
    l0=v.mean(axis=1,keepdims=True)
    d=np.hstack((y0/.52,l0/.047,(u-y0)/.30,(v-l0)/.026))
    dist=cdist(d,d,'sqeuclidean')
    p=_center(.65*np.exp(-.5*dist)+.35*np.exp(-.125*dist))
    return (.17*np.eye(_E)+.23*prior+.20*p+
            .30*_center(cy)+.10*_center(cl))

def _task(y,l,m,e,side,ko,r):
    if side:
        y=y.transpose(0,2,1)
        l=l.transpose(0,2,1)
        m=m.transpose(0,2,1)
    u=la.eigh(ko,check_finite=False)[1][:,-7:]
    mask=m.reshape(-1,_E)
    gram=u.T @ (mask[:,:,None]*u[None,:,:])+.18*np.eye(7)
    rhs=np.stack((y.reshape(-1,_E) @ u,l.reshape(-1,_E) @ u),axis=2)
    b=np.linalg.solve(gram,rhs)
    norm=np.sqrt(np.sum(b*b,axis=1,keepdims=True))
    rms=np.sqrt(np.mean(norm**2,axis=0,keepdims=True))
    b=b/np.maximum(np.sqrt(.58*norm**2+.42*rms**2),1.e-8)
    p,q=b[:,:,0],b[:,:,1]
    f=e[:,side,:,:].reshape(-1,2)/np.array([.48,.044])
    z=e[:,1-side,:,:].reshape(-1,2)/np.array([.76,.065])
    k=.43*(p @ p.T)+.19*(q @ q.T)
    k+=.22*_rbf(np.column_stack((p,q))/.98)+.16*_rbf(np.column_stack((f,z)))
    k=k.reshape(7,_E,7,_E)
    k=k-k.mean(axis=1,keepdims=True)
    k=k-k.mean(axis=3,keepdims=True)
    k*=.45+.55*r[:,None,:,None]
    k=k.reshape(7*_E,7*_E)
    weight=np.repeat(_W,_E)
    return k*weight[:,None]*weight[None,:]/max(np.trace(k)/len(k),1.e-10)

def _kernels(ids,residual,e):
    cnt=np.bincount(ids,minlength=_M).reshape(7,_E,_E)
    m=cnt>0
    zs=[]
    for j in range(3):
        z=np.bincount(ids,weights=residual[:,j],minlength=_M).reshape(7,_E,_E)
        z=z/np.maximum(cnt,1)
        sd=np.sqrt(np.sum(z*z,axis=(1,2))/np.maximum(m.sum(axis=(1,2)),1))
        zs.append(np.clip(z/np.maximum(sd[:,None,None],1.e-9),-3.,3.))
    y,l,p=zs
    chem=_chem()
    ka=_site(e,0,_profile(y,m,1,True),_profile(l,m,1,True),chem)
    kb=_site(e,1,_profile(y,m,2,True),_profile(l,m,2,True),chem)
    hand,symmetric,_=_anion()
    r=.48*hand+.52*_profile(y,m,0)
    paired=m & m.transpose(0,2,1)
    sy=.5*(y+y.transpose(0,2,1))*paired
    rs=.55*symmetric+.45*_profile(sy,paired,0)
    ks=(.31*(ka+kb)+.23*_center(_profile(sy,paired,1,True))+
        .10*chem+.05*np.eye(_E))
    ta=_task(y,l,m,e,0,kb,r)
    tb=_task(y,l,m,e,1,ka,r)
    ga=.84*ka+.16*_center(_profile(p,m,1,True))
    gb=.84*kb+.16*_center(_profile(p,m,2,True))
    return ka,kb,r,ks,rs,ta,tb,ga,gb

def _bonds(X,a,b):
    n=len(a)
    pos=X[:,6:].reshape(-1,5,3)
    types=X[:,2:5,None]==np.array([7.,8.,9.,16.])
    offset=types @ np.array([.065,0.,-.065,.385])
    centers=np.arange(1.25,4.16,.24)
    blocks=[]
    strength=[]
    for side,atom in ((0,a),(1,b)):
        d=np.abs((pos[:,2:]-pos[:,side:side+1]+.5) % 1.-.5)
        yz=np.sum(d[:,:,1:]**2,axis=2)
        mult=2.**np.sum(d[:,:,1:]>.25,axis=2)
        dx=np.stack((d[:,:,0],1.-d[:,:,0]),axis=2)
        r=X[:,5,None,None]*np.sqrt(yz[:,:,None]+dx*dx)
        rc=r-offset[:,:,None]
        deviation=rc-_R6[atom,None,None]
        strength.append(np.sum(mult[:,:,None]*np.exp(-deviation/.37),axis=2)/6.)
        cut=np.clip((4.25-r)/.52,0.,1.)*mult[:,:,None]
        w=cut*(2.35/np.maximum(rc,1.45))**1.65
        shared=np.exp(-.5*((rc[:,:,:,None]-centers)/.315)**2)
        shared=.116*np.sum(shared*w[:,:,:,None],axis=(1,2))
        typed=np.exp(-.5*((r[:,:,:,None]-centers)/.255)**2)
        v=np.sum(typed*w[:,:,:,None],axis=2)
        v=.105*np.einsum('nsc,nst->ntc',v,types)
        size=np.exp(-.5*((deviation[:,:,:,None]+2.10-centers)/.32)**2)
        size=.082*np.sum(size*w[:,:,:,None],axis=(1,2))
        blocks.append(np.column_stack((shared,size,v.reshape(n,-1))))
    width=blocks[0].shape[1]
    vals=np.hstack(blocks)
    vals[np.abs(vals)<1.e-8]=0.
    cols=np.column_stack((a,b))[:,:,None]*width+np.arange(width)
    ptr=2*width*np.arange(n+1)
    out=sp.csr_matrix((vals.ravel(),cols.ravel(),ptr),shape=(n,_E*width))
    out.sum_duplicates()
    out.eliminate_zeros()
    sa,sb=strength
    actual=sa*_V[a,None]+sb*_V[b,None]
    nominal=types @ np.array([3.,2.,1.,2.])
    mismatch=np.arcsinh(np.log((actual+.12)/(nominal+.12)))
    ma=np.arcsinh(np.log(sa.sum(axis=1)+1.e-9))
    mb=np.arcsinh(np.log(sb.sum(axis=1)+1.e-9))
    contrast=mismatch-mismatch.mean(axis=1,keepdims=True)
    an=np.einsum('ns,nst->nt',contrast,types)
    ionic=np.column_stack((ma,mb,mismatch.mean(axis=1),
                           np.sqrt(np.mean(contrast**2,axis=1)),
                           an[:,0],an[:,2],an[:,3]))
    return out,ionic

def _relax(X):
    p=X[:,6:].reshape(-1,5,3)
    d=(p-p[:,1:2]+.25) % .5-.25
    an=d[:,2:]
    avg=an.mean(axis=1)
    ab=np.sqrt(np.sum(d[:,0]**2,axis=1))
    xb=np.sqrt(np.mean(np.sum(an**2,axis=2),axis=1))
    xa=np.sqrt(np.mean(np.sum((an-d[:,:1])**2,axis=2),axis=1))
    spread=np.sqrt(np.mean(np.sum((an-avg[:,None])**2,axis=2),axis=1))
    small=np.arcsinh(35.*np.column_stack((ab,xb,xa,spread)))
    da=np.abs((p[:,2:]-p[:,:1]+.5) % 1.-.5)
    db=np.abs((p[:,2:]-p[:,1:2]+.5) % 1.-.5)
    j=np.argmin(np.sum(db[:,:,1:]**2,axis=2),axis=1)
    axial=np.arange(3)[None,:]==j[:,None]
    eq=~axial
    ax=2.*np.sum(da[:,:,0]*axial,axis=1)
    bx=1.-2.*np.sum(db[:,:,0]*axial,axis=1)
    ae=1.-np.sum(da[:,:,0]*eq,axis=1)
    be=np.sum(db[:,:,0]*eq,axis=1)
    cc=1.-2.*np.abs((p[:,0,0]-p[:,1,0]+.5) % 1.-.5)
    ead=np.sum(eq*(2.*da[:,:,0]-1.+ae[:,None])**2,axis=1)
    ebd=np.sum(eq*(2.*db[:,:,0]-be[:,None])**2,axis=1)
    sep=np.sqrt(.25*(ead+ebd))
    large=np.clip(np.column_stack((ae,be,ax,bx,cc,sep)),0.,1.)
    ev=np.sin(np.pi*db[:,:,0])**2*eq
    ne=ev.sum(axis=1)
    two=.5*(ne**2-np.sum(ev**2,axis=1))
    one=ne-2.*two
    w=np.sin(.5*np.pi*cc)**2
    phase=np.column_stack(((1.-w)*one,(1.-w)*two,
                           w*(1.-one-two),w*one,w*two))
    species=np.column_stack([
        np.sum(ev*((X[:,2:5]==z)-
               np.mean(X[:,2:5]==z,axis=1)[:,None]),axis=1)
        for z in (7,9,16)])
    ua=d[:,0,0]
    ux=np.sum(an[:,:,0]*axial,axis=1)
    ue=.5*np.sum(an[:,:,0]*eq,axis=1)
    mode=np.column_stack((ua,ux,ue,ux-ua,ue-ua,ux-ue))
    return np.column_stack((small,large,phase,species,
                            np.tanh(125.*np.abs(mode))))

def _design(a,b,t):
    n=len(t)
    cols=np.column_stack((2*_E*t+a,2*_E*t+_E+b))
    ind=np.repeat(np.arange(n),2)
    return sp.csr_matrix((np.ones(2*n),(ind,cols.ravel())),shape=(n,14*_E))

def _offsets(design,a,b,t,geom,obs):
    n=len(a)
    p=geom[:,10:18]
    cols=np.column_stack((t,7+a,7+_E+b))
    cols=(8*cols[:,:,None]+np.arange(8)).reshape(n,-1)
    f=sp.csr_matrix((np.tile(p,(1,3)).ravel(),
                     (np.repeat(np.arange(n),24),cols.ravel())),
                    shape=(n,8*(7+2*_E)))
    f.eliminate_zeros()
    d=sp.hstack((design,f),format='csr')
    gram=(d.T @ d).toarray()
    penalty=np.full(len(gram),1.e-7)
    penalty[14*_E:14*_E+56]=.32
    penalty[14*_E+56:]=2.8
    gram.flat[::len(gram)+1]+=penalty
    coef=la.solve(gram,d.T @ obs,assume_a='pos',check_finite=False)
    residual=obs-d @ coef
    e=coef[:14*_E].reshape(7,2,_E,2)
    avg=e.mean(axis=2,keepdims=True)
    e=e-avg
    lp=coef[14*_E:,1].reshape(7+2*_E,8).copy()
    return (avg[:,:,0,1].sum(axis=1),e,lp),residual

def _geometry(X,a,b,t,offsets,geom,ionic):
    mu,e,lp=offsets
    p=geom[:,10:18]
    x=np.log(X[:,5])-mu[t]-np.sum(p*lp[t],axis=1)
    ra=e[t,0,a,1]+np.sum(p*lp[7+a],axis=1)
    rb=e[t,1,b,1]+np.sum(p*lp[7+_E+b],axis=1)
    return np.column_stack((2.*np.arcsinh(11.*(x-ra)),
                            2.*np.arcsinh(17.*(x-rb)),
                            2.*np.arcsinh(31.*(x-ra-rb)),geom,ionic))

def _global(a,b,t,g,e):
    q=g[:,2]
    x,z=g[:,0],g[:,1]
    charge=_T[t]
    d=_V[a]+_V[b]-charge
    h=_H[a]+_H[b]-charge
    centers=np.arange(-5.,7.)
    u=np.exp(-.5*((d[:,None]-centers)/.90)**2)
    v=np.exp(-.5*((h[:,None]-centers)/.85)**2)
    en=_EN[a]-_EN[b]
    size=_RAD[a]-_RAD[b]
    c=np.column_stack((q,x*z,q*q,q*x,q*z,x*x,z*z,
                       en*size,en*q,size*q,size*size,
                       (x-z)**2*.35,np.abs(d),np.abs(h)))
    sm=g[:,3:7]
    lg=g[:,7:13]
    phase=g[:,13:21]
    ion=g[:,27:]
    da=g[:,7,None]**1.55*(e[t,1,a]-e[t,0,a])
    db=g[:,8,None]**1.55*(e[t,0,b]-e[t,1,b])
    trend=.60*(da[:,0]+db[:,0])
    va=e[0,0,a,0]-e[5,0,a,0]
    vb=e[0,1,b,0]-e[5,1,b,0]
    dy=e[t,0,a,0]-e[t,1,b,0]
    dl=20.*(e[t,0,a,1]-e[t,1,b,1])
    transfer=np.column_stack((
        1.8*da[:,0],1.8*db[:,0],19.*da[:,1],19.*db[:,1],
        lg[:,0]*lg[:,1],lg[:,2]*lg[:,3],
        lg[:,4]*lg[:,0],lg[:,4]*lg[:,1],
        lg[:,0]*_V[a]/3.,lg[:,1]*_V[b]/3.,
        lg[:,4]*_V[a]*_V[b]/10.,lg[:,0]*_EN[a],lg[:,1]*_EN[b]
    ))
    slopes=np.column_stack((
        va*q,vb*q,va*vb,va*z,vb*x,dy*q,dl*q,
        dy*x,dy*z,dl*x,dl*z,q*d/3.,q*h/3.,
        ion[:,0]*ion[:,1],ion[:,0]*ion[:,2],ion[:,1]*ion[:,2],
        (_R6[a]-_R6[b])*q
    ))
    features=np.hstack((
        .18*u,.14*v,.085*u*q[:,None],.07*v*q[:,None],
        .13*c,.15*sm,.07*sm*q[:,None],.17*slopes,
        .75*lg,.55*lg**2,.43*lg*dy[:,None],.39*lg*dl[:,None],
        .28*lg*q[:,None],.68*transfer,.7*phase,
        .29*phase*q[:,None],.32*phase*dy[:,None],.09*g[:,21:27],
        .23*ion,.135*ion**2,.08*ion*q[:,None],.05*ion*d[:,None]
    ))
    return features,trend

def _local_features(other,t,g,side,e):
    sm=np.column_stack((g[:,side]/1.35,g[:,2]/1.55,
                        g[:,3:7]/2.1,g[:,7:13]*1.8,g[:,13:21]*.85))
    charge=np.column_stack(((_V[other]-_T[t])/1.14,
                            (_H[other]-_T[t])/1.70,_EN[other]/.92))
    role=1-side
    opposite=e[t,role,other]
    same=e[t,side,other]
    val=e[0,role,other,0]-e[5,role,other,0]
    desc=np.column_stack((opposite[:,0]/.56,opposite[:,1]/.046,
                          same[:,0]/.85,same[:,1]/.065,
                          val/.36,_V[other]/1.85,_EN[other]/.8))
    return sm,charge,desc

def _local_matrix(g,h,s,v,c,d,f,e,t,r,other,other2,k,rg,side):
    a=g[:,side,None]*h[None,:,side]
    b=g[:,2,None]*h[None,:,2]
    w=g[:,3:7] @ h[:,3:7].T
    z=g[:,7:13] @ h[:,7:13].T
    phase=g[:,13:18] @ h[:,13:18].T
    spec=g[:,18:21] @ h[:,18:21].T
    fine=g[:,21:27] @ h[:,21:27].T
    ion=g[:,27:] @ h[:,27:].T
    sim=np.exp(-.5*cdist(s,v,'sqeuclidean'))
    geo=.061*a+.091*b+.026*w+.26*z+.135*sim+.008*fine+.032*ion
    geo+=phase*(.20+.035*a+.05*b)+.33*spec
    geo+=k[other[:,None],other2[None,:]]*(
        .018*a+.029*b+.008*w+.085*z+.08*phase+.10*spec+.012*ion)
    lat=np.exp(-.5*cdist(f,e,'sqeuclidean'))
    geo+=lat*(.085+.024*a+.04*b+.11*z+.05*phase)
    rel=rg[t[:,None],r[None,:]]
    geo*=rel
    geo+=.10*np.exp(-.5*cdist(c,d,'sqeuclidean'))*(.55+.45*rel)
    return geo

def _blocks(a,b,t,g,ka,kb,rg,e):
    result=[]
    for side,own,other,k in ((0,a,b,kb),(1,b,a,ka)):
        s,c,f=_local_features(other,t,g,side,e)
        for j in range(_E):
            ix=np.flatnonzero(own==j)
            if len(ix)==0:
                continue
            x,z,h,u=g[ix],s[ix],c[ix],f[ix]
            r,o=t[ix],other[ix]
            result.append((ix,_local_matrix(x,x,z,z,h,h,u,u,r,r,o,o,k,rg,side)))
    return result

def _local_predict(train,query,alpha,ka,kb,rg,e):
    a,b,t,g=train
    aq,bq,tq,gq=query
    out=np.zeros(len(aq))
    for side,own,other,oq,b2,k in ((0,a,b,aq,bq,kb),(1,b,a,bq,aq,ka)):
        s,c,f=_local_features(other,t,g,side,e)
        sq,cq,fq=_local_features(b2,tq,gq,side,e)
        for j in range(_E):
            iq=np.flatnonzero(oq==j)
            ix=np.flatnonzero(own==j)
            if len(iq)==0 or len(ix)==0:
                continue
            for start in range(0,len(iq),256):
                u=iq[start:start+256]
                mat=_local_matrix(
                    gq[u],g[ix],sq[u],s[ix],cq[u],c[ix],
                    fq[u],f[ix],tq[u],t[ix],b2[u],other[ix],k,rg,side)
                out[u]+=mat @ alpha[ix]
    return out

def _tensor(v,kernels):
    ka,kb,r,ks,rs,ta,tb=kernels[:7]
    u=v.reshape(7,_E,_E)
    ut=u.transpose(0,2,1)
    x=ka @ u @ kb.T
    y=ks @ (u+ut) @ ks.T
    a=np.sqrt(.64-.20*_W**2)
    p=(r*a[:,None]*a[None,:]) @ x.reshape(7,-1)
    p+=.27*(rs @ y.reshape(7,-1))
    p+=.033*(r @ u.reshape(7,-1))
    s=ta @ (u @ kb.T).reshape(-1,_E)
    h=tb @ (ut @ ka.T).reshape(-1,_E)
    return p.ravel()+.165*(s.ravel()+h.reshape(7,_E,_E).transpose(0,2,1).ravel())

def _channels(g):
    q=g[:,2]
    s=.5*(g[:,0]+g[:,1])
    d=.5*(g[:,7]+g[:,8])
    smooth=q/np.sqrt(1.+.15*q*q)
    return np.column_stack((.57*d,.51*q,.455*s,
                            .145*s*smooth,.11*(q*smooth-.45),
                            .18*q*d,.11*(g[:,0]-g[:,1])))

def _structural(ids,iq,alpha,s,sq,kernels):
    v=np.bincount(ids,weights=alpha,minlength=_M)
    out=_tensor(v,kernels)[iq]
    ka=kernels[7]+.52-.118*np.eye(_E)
    kb=kernels[8]+.52-.118*np.eye(_E)
    r=.42+.58*kernels[2]
    for j in range(s.shape[1]):
        w=np.bincount(ids,weights=alpha*s[:,j],minlength=_M)
        x=ka @ w.reshape(7,_E,_E) @ kb.T
        out+=sq[:,j]*(r @ x.reshape(7,-1)).ravel()[iq]
    return out

def _precondition(a,b,t,g,ka,kb,r,features,project):
    va,ua=la.eigh(ka,check_finite=False)
    vb,ub=la.eigh(kb,check_finite=False)
    vr,ur=la.eigh(r,check_finite=False)
    eig=vr[:,None,None]*va[None,:,None]*vb[None,None,:]
    top=np.argsort(eig.ravel())[-150:]
    i,j,k=np.unravel_index(top,eig.shape)
    z=ur[t[:,None],i]*ua[a[:,None],j]
    z*=ub[b[:,None],k]
    z*=np.sqrt(np.maximum(.80*eig.ravel()[top],0.))
    n=len(t)
    slopes=np.zeros((n,6*_E))
    row=np.arange(n)
    slopes[row,a]=.41*g[:,0]
    slopes[row,b+_E]=.41*g[:,1]
    slopes[row,a+2*_E]=.41*g[:,2]
    slopes[row,b+3*_E]=.41*g[:,2]
    slopes[row,a+4*_E]=.59*g[:,7]
    slopes[row,b+5*_E]=.59*g[:,8]
    f=project(np.column_stack((z,slopes,features,.44*z[:,-32:]*g[:,2,None])))
    gram=f.T @ f
    gram.flat[::len(gram)+1]+=.75
    chol=la.cholesky(gram,lower=True,check_finite=False)
    return la.solve_triangular(chol,f.T,lower=True,check_finite=False)

def _solve(rhs,apply,pre,initial,steps):
    x=initial.copy()
    r=rhs-apply(x)
    z=r-pre.T @ (pre @ r)
    p=z.copy()
    rho=r @ z
    for i in range(steps):
        if rho<1.e-24:
            break
        q=apply(p)
        den=p @ q
        if den<=1.e-28:
            break
        step=rho/den
        x+=step*p
        r-=step*q
        z=r-pre.T @ (pre @ r)
        new=r @ z
        p*=new/rho
        p+=z
        rho=new
    return x

def _pilot(a,b,t,g,bonds,y,project):
    n=len(a)
    q=g[:,2]
    s=.10*q*(_T[t]-7.)
    v=np.column_stack((.34*g[:,0],.43*q,.14*q*q,.38*g[:,7],
                       .15*q*g[:,0],s,.15*g[:,27],
                       .34*g[:,1],.43*q,.14*q*q,.38*g[:,8],
                       .15*q*g[:,1],s,.15*g[:,28]))
    cols=7*np.column_stack((a,b+_E))[:,:,None]+np.arange(7)
    f=sp.csr_matrix((v.ravel(),cols.ravel(),14*np.arange(n+1)),
                    shape=(n,14*_E))
    f=sp.hstack((bonds,f),format='csr')
    rhs=f.T @ project(y)

    def apply(x):
        return f.T @ project(f @ x)+8.2*x

    beta=_solve(rhs,apply,np.empty((0,len(rhs))),np.zeros_like(rhs),34)
    return project(f @ beta)

def fit(X,y):
    a,b,t=_encode(X)
    ids=_index(a,b,t)
    n=len(t)
    design=_design(a,b,t)
    normal=(design.T @ design).toarray()
    normal.flat[::len(normal)+1]+=1.e-8
    chol=la.cho_factor(normal,lower=True,check_finite=False)

    def regress(x):
        return la.cho_solve(chol,design.T @ x,check_finite=False)

    def project(x):
        return x-design @ regress(x)

    obs=np.column_stack((y,np.log(X[:,5])))
    geom=_relax(X)
    offsets,residual=_offsets(design,a,b,t,geom,obs)
    effect=offsets[1]
    bonds,ionic=_bonds(X,a,b)
    g=_geometry(X,a,b,t,offsets,geom,ionic)
    pilot=_pilot(a,b,t,g,bonds,residual[:,0],project)
    residual[:,0]-=.89*pilot
    kernels=_kernels(ids,np.column_stack((residual,pilot)),effect)
    ka,kb,r,ks=kernels[:4]
    h,trend=_global(a,b,t,g,effect)
    adjusted=y-trend
    blocks=_blocks(a,b,t,g,ka,kb,_anion()[2],effect)
    kz=.38*np.eye(_E)+.24*(ka+kb)+.14*ks+.115
    pre=_precondition(a,b,t,g,ka,kb,r,h,project)
    s=_channels(g)

    def radial(x):
        return (kz @ (bonds.T @ x).reshape(_E,-1)).ravel()

    def kernel(x):
        out=_structural(ids,ids,x,s,s,kernels)
        out+=h @ (h.T @ x)
        out+=bonds @ radial(x)
        for ix,mat in blocks:
            out[ix]+=mat @ x[ix]
        return out

    noise=(.0078+.002*np.sum(g[:,3:7]**2,axis=1)+
           .008*np.sum(g[:,7:13]**2,axis=1))

    def apply(x):
        return project(kernel(x)+noise*x)

    rhs=project(adjusted)
    alpha=_solve(rhs,apply,pre,np.zeros(n),142)
    scale=max(np.median(np.abs(alpha)),1.e-10)
    noise*=np.clip(np.abs(alpha)/(5.8*scale),1.,8.)**1.55
    alpha=_solve(rhs,apply,pre,alpha,50)
    alpha=project(alpha)
    bias=regress(adjusted-kernel(alpha)).reshape(7,2,_E)
    params=(alpha,bias,offsets,kernels,radial(alpha))
    return params,(a,b,t,g),int(n)

def predict(state,X):
    params,support,retained_rows=state
    alpha,bias,offsets,kernels,radial=params
    a,b,t,g=support
    aq,bq,tq=_encode(X)
    if len(tq)==0:
        return np.empty(0,dtype=float)
    eff=offsets[1]
    ka,kb=kernels[:2]
    ids=_index(a,b,t)
    iq=_index(aq,bq,tq)
    bonds,ionic=_bonds(X,aq,bq)
    gq=_geometry(X,aq,bq,tq,offsets,_relax(X),ionic)
    hq,trend=_global(aq,bq,tq,gq,eff)
    out=trend+bias[tq,0,aq]+bias[tq,1,bq]
    out+=_structural(ids,iq,alpha,_channels(g),_channels(gq),kernels)
    out+=hq @ (_global(a,b,t,g,eff)[0].T @ alpha)
    out+=bonds @ radial
    out+=_local_predict(support,(aq,bq,tq,gq),alpha,
                        ka,kb,_anion()[2],eff)
    return out
