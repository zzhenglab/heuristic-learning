import numpy as np

def _dot(a,b):
    return np.sum(a*b,axis=2)

def _norm(a):
    return np.sqrt(np.maximum(_dot(a,a),1.e-28))

def _unit(a):
    return a/_norm(a)[:,:,None]

def _next(a):
    return np.roll(a,-1,axis=1)

def _collective(q):
    Q=q.reshape(len(q),6,6)
    phase=np.arange(4)[:,None]*np.arange(6)[None,:]*(np.pi/3.)
    c=np.cos(phase)@Q
    s=np.sin(phase)@Q
    power=(c*c+s*s)/6.
    power*=np.array([.70,.95,.90,1.,1.25,1.08])
    mask=np.ones((4,6),dtype=bool)
    mask[:2,1]=False
    mask[:2,5]=False
    return power[:,mask].T.copy()

def _radial(rad):
    R=np.stack(rad,axis=2)*np.array([.8,1.,6.,4.,4.,14.,10.,10.,10.,6.,6.,5.])
    offset=np.array([0.,.5,.5,1.,1.5,1.,1.5,0.,0.,0.,0.,0.])
    phase=np.arange(4)[:,None,None]*(np.arange(6)[:,None]+offset)*(np.pi/3.)
    phase[:,:,[8,10]]+=np.pi/2.
    trig=np.stack((np.cos(phase),np.sin(phase)))
    return np.einsum('akij,nij->akjn',trig,R,order='C')

def _geom(X):
    C,H=X[:,:6],X[:,6:]
    h=H-C
    a=_next(C)-C
    l,r=_norm(h),_norm(a)
    h,a=_unit(h),_unit(a)
    b=-np.roll(a,1,axis=1)
    n=_unit(np.cross(a,b))
    s=_unit(np.cross(a-h,b-h))
    sn=_next(s)
    an1=np.arccos(np.clip(_dot(a,h),-1.,1.))-2*np.pi/3
    an2=np.arccos(np.clip(_dot(b,h),-1.,1.))-2*np.pi/3
    t=.5*(an2-an1)
    p=_dot(h,n)
    e=np.arccos(np.clip(_dot(a,b),-1.,1.))-2*np.pi/3
    f=_dot(a,np.cross(n,_next(n)))
    pa=3.*_dot(s,h)
    den=(1.-_dot(s,a)**2)*(1.-_dot(sn,a)**2)
    ft=_dot(a,np.cross(s,sn))/np.sqrt(np.maximum(den,1.e-20))
    x=-np.expm1(-1.88*(l-1.09))/(1.88*.030)
    z=-np.expm1(-1.95*(r-1.40))/(1.95*.034)
    q=np.stack((x,e/.055,t/.075,pa/.095,z,ft/.115),axis=2)
    q=q.reshape(len(X),36)
    extra=[]
    rad=[x,z]
    for A,B,k,r0,scale,both in (
        (H,H,1,2.49,.12,0),(H,H,2,4.31,.008,0),
        (H,H,3,4.98,.003,0),(C,C,2,2.425,.65,0),
        (C,C,3,2.80,.32,0),(H,C,1,2.16,.60,1),
        (H,C,2,3.41,.05,1),(H,C,3,3.89,.02,0)):
        d=_norm(A-np.roll(B,-k,axis=1))-r0
        g=-np.expm1(-1.6*d)/1.6
        if both:
            d2=_norm(A-np.roll(B,k,axis=1))-r0
            g2=-np.expm1(-1.6*d2)/1.6
            rad.extend((.5*(g+g2),.5*(g-g2)))
        else:
            rad.append(g)
        for alpha in (2.15,3.75):
            w=np.sum(np.expm1(np.clip(-alpha*d,-30.,30.)),axis=1)
            if both:
                w+=np.sum(np.expm1(np.clip(-alpha*d2,-30.,30.)),axis=1)
            extra.append(scale*w)
    ov=_dot(s,sn)-2.5*_dot(s,a)*_dot(sn,a)
    beta=np.exp(-2.45*(r-1.40))*ov
    br=beta*beta
    aa=np.sum(br,axis=1)
    bb=.5*(aa*aa-np.sum(br*br,axis=1))-np.sum(br*_next(br),axis=1)
    dd=np.abs(np.prod(beta[:,::2],axis=1)+np.prod(beta[:,1::2],axis=1))
    pi=np.sqrt(3.*aa)
    for k in range(6):
        g=pi*pi-aa
        pi-=(g*g-4.*bb-8.*dd*pi)/np.maximum(4.*pi*g-8.*dd,1.e-28)
    extra.append(-110.*(pi-(2./3.)*np.sum(beta,axis=1)))
    m=_unit(np.cross(h,a))
    o=_unit(np.cross(a,_next(h)))
    for w in (f*f,1.-_dot(s,sn)**2,1.-_dot(m,o)**2,
              2.-_dot(m,_next(n))**2-_dot(o,n)**2):
        extra.append(2.*np.sum(w,axis=1))
        extra.append(1.5*np.sum(w*z*.034,axis=1))
        extra.append(.35*np.sum(w*w,axis=1))
    for w in (p,f):
        bend=1.-np.sqrt(np.maximum(0.,1.-w*w))
        extra.append(12.*np.sum(bend-.5*w*w,axis=1))
    pyr=p*np.sin(e+2*np.pi/3)
    extra.append(8.*np.sum(pyr*pyr,axis=1))
    extra.append(4.*np.sum(pyr*_next(pyr),axis=1))
    extra.append(4.*np.sum((pyr-_next(pyr))*f,axis=1))
    for d,w in ((1,4.),(2,15.),(3,6.),(4,3.)):
        extra.append(w*np.sum(an1**d+an2**d,axis=1))
    for w in (x,z,e/.055):
        extra.append(.000012*np.sum(w**5,axis=1))
    return q,np.stack(extra,axis=1),_radial(rad),_collective(q)

def _terms(d):
    j=np.arange(6)[:,None]
    for k in range(1,d):
        i,a=np.nonzero(j[:,-1:]<=np.arange(36))
        j=np.column_stack((j[i],a))
    t=j%6
    pos=np.sort(2*(j//6)+(t>=4),axis=1)
    gap=np.diff(np.column_stack((pos,pos[:,0]+12)),axis=1)
    width=12-np.max(gap,axis=1)
    ok=np.sum((t==3)|(t==5),axis=1)%2==0
    if d==4:
        ok &= width<=3
    j,width=j[ok],width[ok]
    t=j%6
    rev=6*((-(j//6)-(t>=4))%6)+t
    sign=1-2*(np.sum((t==2)|(t==3),axis=1)%2)
    powers=36**np.arange(d-1,-1,-1,dtype=np.int64)
    code=j@powers
    keep=np.ones(len(j),dtype=bool)
    ids=[]
    for k in range(12):
        g=np.sort(((j if k<6 else rev)+6*(k%6))%36,axis=1)
        ids.append(g)
        c=g@powers
        keep &= c>=code
        if k>=6:
            keep &= (c!=code)|(sign>0)
    ids=np.stack(ids,axis=0)[:,keep,:]
    sg=np.ones((12,np.sum(keep)))
    sg[6:]*=sign[keep]
    width=width[keep]
    t=t[keep]
    if d<=2:
        w=(.45 if d==1 else .16)*np.exp(-.37*width)
        group=np.ones(len(w),dtype=np.int64)
    elif d==3:
        nh=np.sum((t==0)|(t==2)|(t==3),axis=1)
        w=.0056*np.exp(-.32*width-.085*np.maximum(width-2,0)*nh)
        w*=np.prod(np.array([.70,1.,.94,1.,1.15,1.08])[t],axis=1)
        group=np.where(width<=2,2,np.where(nh==0,3,np.where(width<=4,4,5)))
    else:
        w=.00040*np.exp(-.34*width)
        w*=np.prod(np.array([.83,.94,1.,1.09,.93,1.08])[t],axis=1)
        group=np.where(width<=2,6,7)
    if d>=3:
        group+=7*np.any((t==3)|(t==5),axis=1)
    return ids,sg,.5*w,group

def _window():
    return np.concatenate((np.array([34,35]),np.arange(12)))

def _pairmap(n):
    a,b=np.triu_indices(n)
    m=np.zeros((n,n),dtype=np.int64)
    m[a,b]=np.arange(len(a))
    m[b,a]=m[a,b]
    return m

def _compile(recipes,coef):
    out=[]
    start=0
    for d in range(1,5):
        ids,sg,w=recipes[d-1]
        c=w*coef[start:start+len(w)]
        start+=len(w)
        j=ids.reshape(-1,d)
        values=(sg*c).ravel()
        if d==1:
            out.append(np.bincount(j[:,0],weights=values,minlength=36))
        elif d==2:
            M=np.zeros((36,36))
            np.add.at(M,(j[:,0],j[:,1]),values)
            out.append(M)
        elif d==3:
            M=np.zeros((36,666))
            pair=_pairmap(36)
            np.add.at(M,(j[:,0],pair[j[:,1],j[:,2]]),values)
            out.append(M)
        else:
            j=np.vstack((ids[0],ids[6]))
            values=np.concatenate((c,c*sg[6]))
            left=np.ones(len(j),dtype=bool)
            win=_window()
            n=len(win)
            size=n*(n+1)//2
            M=np.zeros((size,size))
            pair=_pairmap(n)
            loc=np.full(36,-1,dtype=np.int64)
            loc[win]=np.arange(n)
            for k in range(6):
                g=loc[(j+6*k)%36]
                take=left & np.all(g>=0,axis=1)
                a,b,e,f=np.sort(g[take],axis=1).T
                np.add.at(M,(pair[a,b],pair[e,f]),values[take])
                left[take]=False
            out.append(M)
    return tuple(out)

def _radius(q):
    a=q-np.mean(q,axis=0)
    e,U=np.linalg.eigh(a.T@a/len(q))
    modes=(a@U[:,-30:])/np.sqrt(np.maximum(e[-30:],1.e-9))
    h=np.clip(np.mean(modes*modes,axis=1),.3,2.4)**4
    return h/np.maximum(np.mean(h),1.e-10)

def _estimate(A,y,group,h):
    ev,U=np.linalg.eigh(A.T@A)
    ev=np.maximum(ev,0.)
    proj=U.T@y
    weak=(1.e-5/(ev+1.e-5))**2
    noise=max(1.e-6,(weak@(proj*proj))/max(1.,np.sum(weak)-1.))
    inv=1./(ev+noise)
    Z=(A@U)*np.sqrt(inv)
    S=Z@Z.T
    r=Z@(proj*np.sqrt(inv))
    G=np.eye(16)[group]
    J=np.column_stack((np.ones(len(y)),h))
    M=np.zeros((18,18))
    v=np.zeros(18)
    M[:16,:16]=G.T@((S*S)@G)
    v[:16]=G.T@(r*r)
    V=(U*(noise*inv))@U.T-1./len(y)
    T=A@V
    M[:16,16:]=G.T@((T*T)@J)/noise
    M[16:,:16]=M[:16,16:].T
    M[16:,16:]=J.T@((V*V)@J)
    residual=V@y
    v[16:]=J.T@(residual**2)/noise
    prior=np.array([10.,5.,5.,5.,5.,5.,6.,8.,8.,5.,5.,5.,5.,6.,8.,6.,4.,4.])
    M.flat[::19]+=prior
    prior[-2:]*=np.array([.6,.4])
    comp=np.clip(np.linalg.solve(M,v+prior),.08,16.)
    scale=comp[group]
    K=A.T@(scale[:,None]*A)
    r=np.abs(residual)/np.sqrt(np.maximum(np.diag(V),1.e-12))
    robust=np.maximum(1.,r/max(1.e-8,3.8*np.median(r)))
    K.flat[::len(y)+1]+=noise*(J@comp[16:])*robust
    z=np.linalg.solve(K,np.column_stack((y,np.ones(len(y)))))
    delta=np.sum(z[:,0])/np.sum(z[:,1])
    return scale*(A@(z[:,0]-delta*z[:,1])),delta

def fit(X,y):
    order=np.lexsort(np.column_stack((X.reshape(len(y),36),y)).T)
    y=y[order]
    q,extra,F,U=_geom(X[order])
    h=_radius(q)
    q=q.T.copy()
    m=extra.shape[1]
    i,j=np.triu_indices(12)
    a,b=np.triu_indices(20)
    R=.001*np.sum(F[:,:,i]*F[:,:,j],axis=0).reshape(312,len(y))
    blocks=[extra.T,R,.00016*U[a]*U[b]]
    g=np.zeros(m+522,dtype=np.int64)
    g[m:m+312]=15
    g[-210:]=8
    groups=[g]
    recipes=[]
    for d in range(1,5):
        ids,sg,w,group=_terms(d)
        recipes.append((ids,sg,w))
        groups.append(group)
        B=np.zeros((len(w),len(y)))
        for k in range(12):
            idx=ids[k]
            v=q[idx[:,0]]
            for l in range(1,d):
                v*=q[idx[:,l]]
            B+=v*sg[k,:,None]
        blocks.append(B*w[:,None])
    A=np.vstack(blocks)
    mu=np.mean(A,axis=1)
    A-=mu[:,None]
    ym=np.mean(y)
    coef,delta=_estimate(A,y-ym,np.concatenate(groups),h)
    bias=ym+delta-mu@coef
    D=np.zeros((4,12,12))
    D[:,i,j]=.001*coef[m:m+312].reshape(4,78)
    E=np.zeros((20,20))
    E[a,b]=.00016*coef[m+312:m+522]
    mats=_compile(recipes,coef[m+522:])+(D,E)
    P=1+m+sum(M.size for M in mats)
    return (bias,coef[:m].copy(),mats),P,0

def _pairs(q):
    n,k=q.shape
    v=np.empty((n*(n+1)//2,k))
    a=0
    for i in range(n):
        np.multiply(q[i],q[i:],out=v[a:a+n-i])
        a+=n-i
    return v

def predict(state,X):
    bias,c,mats=state
    q,extra,F,U=_geom(X)
    q=q.T.copy()
    result=extra@c+mats[0]@q
    result+=np.sum(F*(mats[4]@F),axis=(0,1,2))
    result+=np.einsum('ij,ij->j',U,mats[5]@U)
    result+=np.einsum('ij,ij->j',q,mats[1]@q)
    result+=np.einsum('ij,ij->j',q,mats[2]@_pairs(q))
    win=_window()
    loc=(win[:,None]+6*np.arange(6))%36
    a,b=np.triu_indices(len(win))
    odd=(win%6==3)|(win%6==5)
    parity=odd[a]^odd[b]
    pairs=_pairs(q[loc].reshape(len(win),6*len(X)))
    for mask in (parity,~parity):
        i=np.nonzero(mask)[0]
        v=pairs[i]
        M=mats[3][np.ix_(i,i)]
        vals=np.einsum('ij,ij->j',v,M@v)
        result+=vals.reshape(6,len(X)).sum(axis=0)
    return result+bias
