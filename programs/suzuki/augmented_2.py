def _encode(X):
    a,b,l,k,s=X.T
    p=np.where(a<3,a,3*a-6+np.minimum(b,2))
    return np.column_stack((p,l,s,k))

def _same(x):
    x=np.array(x)
    return 1.*(x[:,None]==x[None,:])

def _priors(n):
    q=_same([0]*3+[3]*3+[4]*3+[5]*3+[6]*3)
    b=_same([2]*3+[0,1,3]*4)
    f=_same([2,0,1]+[0,1,2]*4)
    r=_same([0]*3+[1]*12)
    v=_same([1,0,0]+[0,0,1]*4)
    l=_same([0,1,2,1,3,3,0,4,4,5,6,6])
    k=_same([0,1,2,3,3,2,3,4])
    p=.15+.20*q+.14*b+.11*f+.09*r+.08*v+.23*np.eye(15)
    t=.12+.18*q+.15*b+.09*f+.07*v+.39*np.eye(15)
    a=[p[:n,:n].copy(),.49+.10*l+.41*np.eye(12),
       .67+.33*np.eye(4),
       .947+.010*k+np.diag([.038,.047,.035,.044,.051,.030,.042,.067])]
    c=[t[:n,:n].copy(),.30+.10*l+.60*np.eye(12),
       .35+.65*np.eye(4),
       .12+.10*k+np.diag([.68,.79,.75,.82,.85,.70,.73,.92])]
    return a,c

def _moment(M,H,n,prior,strength):
    E=M+(M@H@M)/n
    E=(E+E.T)*.5
    scale=max(1.e-9,np.trace(E)/len(M))
    return (n*E/scale+strength*prior)/(n+strength),scale

def _update(K,prior,pieces,bins,T,D,amp,extra,strength):
    count=384.*len(K[0])
    full=amp*pieces[0]*pieces[1]*pieces[2]
    ratio=max(.05,1.+np.sum(T*full)/count)
    factor=ratio
    new=[]
    for j in range(3):
        m=len(K[j])
        W=amp*T*pieces[(j+1)%3]*pieces[(j+2)%3]
        H=np.bincount(bins[j],weights=W.ravel(),
                      minlength=m*m).reshape(m,m)
        P,s=_moment(K[j],H,count/m,prior[j],strength[j])
        new.append(P)
        factor*=s/ratio
    n=count/8.+extra
    rb=max(.05,1.+np.sum(D*K[3])/(8*n))
    P,s=_moment(K[3],D,n,prior[3],strength[3])
    new.append(P)
    adjust=s/rb
    return new,amp*min(2.5,max(.4,factor*adjust)),adjust

def _complete(U,V,W,ii,jj,loc,grid,coef,moments):
    C=[]
    Z=V[jj]
    precision=np.zeros((len(ii),len(ii)))
    for j in range(8):
        c=(U*W[:,j])@U.T
        if moments:
            C.append(c)
        part=c.ravel()[loc]
        part*=Z[:,j,None]
        part*=Z[None,:,j]
        precision+=part
    if moments:
        inv=la.inv(precision,check_finite=False)
        inv=(inv+inv.T)*.5
        delta=inv@coef[ii,jj]
    else:
        inv=()
        factor=la.cho_factor(precision,check_finite=False)
        delta=la.cho_solve(factor,coef[ii,jj],check_finite=False)
    grid[ii,jj]-=delta
    coef=U@((U.T@grid@V)*W)@V.T
    return coef,C,inv

def _uncertainty(C,inv,Z,loc,V,e,P,R):
    m=len(P)
    T,S=np.zeros((m,m)),np.zeros((m,m))
    z=np.zeros((8,8))
    diag1=np.zeros(8)
    diag2=np.zeros(8)
    for j in range(8):
        v=Z[:,j]
        weight=inv*v[:,None]
        weight*=v[None,:]
        M=np.bincount(loc.ravel(),weights=weight.ravel(),
                      minlength=m*m).reshape(m,m)
        c=C[j]
        Q=(c@M)@c
        T+=e[j]*Q
        S+=Q
        diag1[j]=np.sum(Q*P)
        diag2[j]=np.sum(Q*R)
        z[j]=((inv*c.ravel()[loc])@v)@Z
    diff=e[None,:]-e[:,None]
    d=(z-z.T)/np.where(np.abs(diff)>1.e-10,diff,1.)
    f=z-e[None,:]*d
    ids=np.arange(8)
    d[ids,ids]=diag1
    f[ids,ids]=diag2
    return T,S,V@((d+d.T)*.5)@V.T,V@((f+f.T)*.5)@V.T

def _channels(groups,rows,base,zero,seen,grid,coef,G,H,
              ag,ah,P,R,noise,U,V,W,ii,jj,loc):
    m=len(groups)
    B,E=G[3],H[3]
    ordinary=(ag*(coef@B),ah*(coef@E))
    if np.sum(zero)==0:
        return (G[:3],H[:3],ordinary,())
    Z=np.zeros((m,8))
    Z[rows,base]=zero
    ip,jp=np.where(seen-Z==0)
    lp=ip[:,None]*m+ip[None,:]
    pos,unused,temp=_complete(U,V,W,ip,jp,lp,grid,coef,False)
    positive=(ag*(pos@B),ah*(pos@E))
    p=groups[rows,0]
    n=len(G[0])
    counts=np.bincount(p,minlength=n)
    number=np.bincount(p,weights=zero,minlength=n)
    prior=(number+8.*np.mean(zero))/(counts+8.)
    sd=np.sqrt(.008+prior*(1.-prior))
    R0=R-np.diag(noise)
    mu=(P@(pos@B)+R0@(pos@E))[rows,base]
    avg=np.bincount(p,weights=mu,minlength=n)/np.maximum(1.,counts)
    dx=mu-avg[p]
    xy=np.bincount(p,weights=dx*zero,minlength=n)
    xx=np.bincount(p,weights=dx*dx,minlength=n)
    common=np.sum(xy)/(40.+np.sum(xx))
    slope=.45*(xy+32.*common)/(xx+32.)
    prior=prior-slope*avg
    Z[rows,base]=(zero-prior[p]-slope[p]*mu)/sd[p]
    Q=P+1.5*R0
    L=.75*B+.25*E
    d,u=la.eigh(Q,check_finite=False)
    e,v=la.eigh(L,check_finite=False)
    nugget=max(.001,2.*np.mean(np.diag(Q))*np.mean(np.diag(L)))
    w=1./(nugget+np.maximum(0.,d[:,None]*e[None,:]))
    c=u@((u.T@Z@v)*w)@v.T
    if len(ii):
        c,unused,temp=_complete(u,v,w,ii,jj,loc,Z,c,False)
    return (G[:3],H[:3],ordinary,(positive,prior,slope,sd,c@L,ag,1.5*ah))

def _joint(groups,rows,base,response,zero,n,parents,offset):
    m=len(groups)
    grid=np.zeros((m,8))
    grid[rows,base]=response
    seen=np.zeros((m,8))
    seen[rows,base]=1.
    ii,jj=np.where(seen==0)
    loc=ii[:,None]*m+ii[None,:]
    if len(ii):
        means=grid.sum(axis=1)/seen.sum(axis=1)
        diff=(grid-means[:,None])*seen
        offsets=diff.sum(axis=0)/np.maximum(1.,seen.sum(axis=0))
        grid[ii,jj]=means[ii]+offsets[jj]
    A,C=_priors(n)
    for prior,parent in zip([A,C],parents):
        for j in range(4):
            M=parent[j]
            if j==0:
                M=M[offset:offset+n,offset:offset+n]
            prior[j]=.38*prior[j]+.62*M*(len(M)/np.trace(M))
    G,H=list(A),list(C)
    ag,ah=1.,.065
    noise=np.ones(m)*.024
    ix=[groups[:,j] for j in range(3)]
    bins=[(v[:,None]*len(G[j])+v[None,:]).ravel()
          for j,v in enumerate(ix)]
    for step in range(23):
        g=[G[j][v[:,None],v[None,:]] for j,v in enumerate(ix)]
        h=[H[j][v[:,None],v[None,:]] for j,v in enumerate(ix)]
        P=ag*g[0]*g[1]*g[2]
        R=ah*h[0]*h[1]*h[2]+np.diag(noise)
        B,E=G[3],H[3]
        d,U=la.eigh(P,R,check_finite=False)
        e,V=la.eigh(B,E,check_finite=False)
        d=np.maximum(0.,d)
        e=np.maximum(0.,e)
        W=1./(1.+d[:,None]*e[None,:])
        coef=U@((U.T@grid@V)*W)@V.T
        refresh=step>=7 and (step==7 or step%2==0)
        if refresh and len(ii):
            coef,blocks,inv=_complete(U,V,W,ii,jj,loc,grid,coef,step<22)
        if step==22:
            model=_channels(groups,rows,base,zero,seen,grid,coef,G,H,
                            ag,ah,P,R,noise,U,V,W,ii,jj,loc)
            var=pooled[:,None]*np.diag(E)[None,:]
            for K,amp in [(G,ag),(H,ah)]:
                vv=[1./np.diag(la.inv(x)) for x in K[:3]]
                a=amp*np.mean(vv[1])*np.mean(vv[2])
                var+=a*vv[0][:,None]*np.diag(K[3])[None,:]
            return (model,var),(G,H)
        t=(U*(W@e))@U.T
        s=(U*W.sum(axis=1))@U.T
        a=(V*(d@W))@V.T
        b=(V*W.sum(axis=0))@V.T
        T=(coef@B)@coef.T-t
        S=(coef@E)@coef.T-s
        D=(coef.T@P)@coef-a
        F=(coef.T@R)@coef-b
        if step>=7 and len(ii):
            mass=[np.trace(x) for x in (t,s,a,b)]
            if refresh:
                corr=_uncertainty(blocks,inv,V[jj],loc,V,e,P,R)
                previous=mass
            for j,x in enumerate((T,S,D,F)):
                x+=corr[j]*(mass[j]/max(1.e-12,previous[j]))
        G,ag,unused=_update(G,A,g,bins,T,D,ag,0,[11.,12.,7.,9.])
        H,ah,adjust=_update(H,C,h,bins,S,F,ah,m,[20.,20.,10.,15.])
        rho=np.maximum(.0002,adjust*(noise+noise*noise*np.diag(S)/8.))
        avg=np.mean(rho)
        if step<7:
            noise=np.ones(m)*max(.003,avg)
        else:
            num=np.bincount(ix[0],weights=rho,minlength=n)
            den=np.bincount(ix[0],minlength=n)
            pooled=(num+3.*avg)/(den+3.)
            noise=np.maximum(.0005,(8.*rho+4.*avg+3.*pooled[ix[0]])/15.)

def _softlog(x):
    t=x/14.
    return np.where(t>=0.,1.,-1.)*np.log(np.abs(t)+np.sqrt(1.+t*t))

def _inverse(v):
    a=np.exp(np.clip(.5*v,-5.,5.))
    b=1./a
    return 48.+(a-b)/(a+b)*np.sqrt(2916.+49.*(a+b)**2)

def fit(X,y):
    codes=_encode(X)
    key=(codes[:,0]*12+codes[:,1])*4+codes[:,2]
    order=np.argsort(key*8+codes[:,3])
    ids,rows=np.unique(key[order],return_inverse=True)
    groups=np.column_stack((ids//48,(ids//4)%12,ids%4))
    base=codes[order,3]
    target=y[order]
    zero=1.*(target<=0.)
    z=_softlog(target+6.)-_softlog(102.-target)
    center=float(np.mean(z))
    scale=float(max(1.e-8,np.std(z)))
    response=(z-center)/scale
    model,parents=_joint(groups,rows,base,response,zero,15,(),0)
    weights=np.zeros((15,2))
    local=[]
    bounds=[0]
    for j in range(5):
        lo=bounds[-1]
        hi=lo+int(np.sum(groups[:,0]//3==j))
        bounds.append(hi)
        sub=groups[lo:hi].copy()
        sub[:,0]-=3*j
        keep=(rows>=lo)&(rows<hi)
        part,unused=_joint(sub,rows[keep]-lo,base[keep],
                           response[keep],zero[keep],3,parents,3*j)
        local.append(part)
        a=slice(3*j,3*j+3)
        ratios=[]
        for K in parents:
            P=K[0]
            conditional=np.diag(la.inv(la.inv(P)[a,a]))
            ratios.append(np.clip(conditional/np.diag(P[a,a]),0.,1.))
        mean=.045+.46*ratios[0]
        contrast=.05+.30*ratios[1]
        if j==2:
            mean=.74+.18*ratios[0]
            contrast=.18+.34*ratios[1]
        gate=np.column_stack((mean,contrast))
        odds=gate/(1.-gate)
        ratio=np.mean(model[1][a],axis=1)/np.mean(part[1],axis=1)
        odds*=ratio[:,None]**.35
        weights[a]=odds/(1.+odds)
    return ((center,scale,model,local,weights),tuple(bounds),(groups,))

def _estimate(fitted,groups,q,center,scale):
    model,var=fitted
    G,H,ordinary,extra=model
    K=G[0][q[:,0,None],groups[None,:,0]]
    J=H[0][q[:,0,None],groups[None,:,0]]
    for j in range(1,3):
        K*=G[j][q[:,j,None],groups[None,:,j]]
        J*=H[j][q[:,j,None],groups[None,:,j]]
    p=q[:,0]
    A,B=ordinary
    mu=center+scale*(K@A+J@B)
    delta=scale*np.sqrt(3.*np.maximum(0.,var[p]))
    low=np.clip(_inverse(mu-delta),0.,100.)
    high=np.clip(_inverse(mu+delta),0.,100.)
    full=(low+4.*_inverse(mu)+high)/6.
    if len(extra):
        positive,prior,slope,sd,C,a,b=extra
        A,B=positive
        u=K@A+J@B
        signal=_inverse(center+scale*u)
        chance=prior[p,None]+slope[p,None]*u+sd[p,None]*((a*K+b*J)@C)
        full=.52*full+.48*(1.-np.clip(chance,0.,1.))*signal
    return full

def predict(state,X):
    learned,bounds,examples=state
    center,scale,model,local,weights=learned
    groups=examples[0]
    codes=_encode(X)
    answer=np.zeros(len(codes))
    for start in range(0,len(codes),384):
        q=codes[start:start+384]
        value=_estimate(model,groups,q,center,scale)
        for j in range(5):
            take=q[:,0]//3==j
            if np.any(take):
                sub=groups[bounds[j]:bounds[j+1]].copy()
                sub[:,0]-=3*j
                x=q[take].copy()
                w=weights[x[:,0]]
                x[:,0]-=3*j
                diff=_estimate(local[j],sub,x,center,scale)-value[take]
                avg=np.mean(diff,axis=1)
                value[take]+=w[:,1,None]*diff+((w[:,0]-w[:,1])*avg)[:,None]
        answer[start:start+len(q)]=value[np.arange(len(q)),q[:,3]]
    return np.clip(answer,0.,100.)
