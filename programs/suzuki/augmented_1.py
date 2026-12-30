def _codes(X):
    a,b=X[:,0],X[:,1]
    h=np.maximum(a-2,0)
    o=np.where(a<3,a,np.where(b==3,0,b+1))
    p=h*3+o
    l,t,s=X[:,2],X[:,3],X[:,4]
    return np.array([p*32+t*4+s,l]).T.copy(),(p*12+l)*32+t*4+s

def _transform(y):
    r=np.clip((y-52.0)/53.0,-0.985,0.985)
    u=r/np.sqrt(2.0+2.0*np.sqrt(1.0-r*r))
    u=u/np.sqrt(2.0+2.0*np.sqrt(1.0-u*u))
    p,a=u,u
    for k in range(1,11):
        p=p*u*u*((2*k-1)**2/(2*k*(2*k+1)))
        a=a+p
    return 212.0*a+(y-52.0-53.0*r)/np.sqrt(1.0-r*r)

def _reverse(z):
    u=np.clip(z/53.0,-1.5707963267948966,1.5707963267948966)
    p,a=u,u
    for k in range(1,11):
        p=-p*u*u/(2*k*(2*k+1))
        a=a+p
    return a

def _split(z):
    parts=[z.reshape(15,12,8,4,2)]
    for j in range(1,4):
        low=[p.mean(axis=j,keepdims=True) for p in parts]
        parts=low+[p-q for p,q in zip(parts,low)]
    return parts

def _apply(a,p,t):
    return (a @ p.reshape(15,-1)).reshape(
        15,12 if t%2 else 1,8 if (t//2)%2 else 1,4 if t//4 else 1,2)

def _inverse(a):
    f=la.cho_factor(a.T,lower=True,overwrite_a=True,check_finite=False)
    return la.cho_solve(f,np.eye(len(a)).T,overwrite_b=True,check_finite=False)

def _prior(df):
    p=np.arange(15)
    h,o=p//3,p%3
    same=(h[:,None]==h[None,:])*1.0
    boron=(o[:,None]==o[None,:])-1.0/3.0
    f=(h[:,None]>0)*(h[None,:]>0)
    r=(h[:,None]==0)*(h[None,:]==0)
    a=np.ones((15,15))/15.0
    b=same/3.0-a
    c,d=boron*f/4.0,boron*r
    e=np.eye(15)-a-b-c-d
    q=(o==0)-1.0/3.0
    w=1.5*q[:,None]*q[None,:]*f
    u,z=w/4.0,w*(same-0.25)
    proj=(a,b,u,c-u,d,z,e-z)
    v=((500.,160.,95.,28.),(95.,60.,30.,12.),
       (9.,8.,8.,2.),(10.,4.,3.,1.5),
       (24.,28.,16.,6.),(35.,20.,12.,5.),
       (8.,5.,4.,2.),(6.,3.,2.,0.))
    matrices=[]
    for t,(j,x,y,k) in enumerate(v):
        m=15*j*a+3.75*x*b+6*y*c
        m+=1.5*(0.6*y+k)*d+2*k*e
        matrices.append(m*(384.0/df[t]))
    return np.array(matrices),proj

def _missing(inv,mask,bounds,table):
    v=np.zeros((8,15,15))
    for i in range(15):
        a=slice(bounds[i],bounds[i+1])
        for j in range(i+1):
            b=slice(bounds[j],bounds[j+1])
            x,m=inv[a,b],mask[a,b]
            r=np.array([x[m==k].sum() for k in range(8)]) @ table
            v[:,i,j]=r
            v[:,j,i]=r
    return v

def _pool(raw,prior,proj,df):
    ii=np.arange(15)
    g=sum(df[t]*raw[t] for t in range(1,8))
    g/=max(1.e-10,g[ii,ii].mean())
    activity=np.sqrt(0.12+0.88*np.clip(g[ii,ii],0.08,3.0))
    scale=activity[:,None]*activity[None,:]
    freedom=(0.,0.64,0.59,0.67,0.53,0.68,0.63,0.53)
    updated=raw.copy()
    for t in range(1,8):
        a=raw[t]
        z=a/scale
        pooled=scale*sum(p*((p*z).sum()/d)
                         for p,d in zip(proj,(1,4,1,1,2,3,3)))
        level=max(1.e-10,a[ii,ii].mean())
        pooled*=level/max(1.e-10,pooled[ii,ii].mean())
        if t<7:
            pooled=0.62*pooled+0.38*level*g
        u=freedom[t]
        updated[t]=0.975*(u*a+(1-u)*pooled)+0.025*prior[t]
    return updated,activity

def _modes(parts,cov,noise,df,weights,activity):
    dims=(12,8,4)
    ii=np.arange(15)
    latent,rel=[],[]
    for t in range(8):
        a=cov[t] @ _inverse(cov[t]+np.eye(15)*noise)
        p=_apply(a,parts[t],t)
        p=p/np.sqrt(activity[:,None,None,None,None])
        latent.append(p*np.sqrt(weights))
        rel.append(max(0.0,a[ii,ii].mean()))
    result=[]
    for j,k in enumerate(dims):
        prior=(np.eye(k)-1.0/k)*(k/(k-1.0))
        g=np.zeros((k,k))
        total=0.0
        for t in range(1,8):
            if (t//(2**j))%2:
                left=15
                for q in range(j):
                    if (t//(2**q))%2:
                        left*=dims[q]
                p=latent[t]
                x=(p-0.72*p.mean(axis=0,keepdims=True)).reshape(left,k,-1)
                x=np.array([x[:,i,:].reshape(-1) for i in range(k)])
                w=(df[t]/(k-1))**0.38*rel[t]**0.85
                g+=w*k*(x @ x.T)/max(1.e-12,(x*x).sum())
                total+=w
        rho=(0.64,0.64,0.58)[j]
        result.append((1-rho)*prior+rho*g/max(1.e-12,total))
    return tuple(result)

def _structure(ids,targets,weights):
    grid=np.zeros((5760,2))
    grid[ids]=targets
    given=_split(grid)
    absent=np.ones(5760,dtype=bool)
    absent[ids]=False
    holes=np.arange(5760)[absent]
    pairs=holes//384
    bounds=[0]
    for i in range(15):
        bounds.append(bounds[-1]+int((pairs==i).sum()))
    mask=np.zeros((len(holes),len(holes)),dtype=np.int64)
    table=np.ones((8,8))/384.0
    for j,k in enumerate((12,8,4)):
        u=(holes//(32,4,1)[j])%k
        mask+=(2**j)*(u[:,None]==u[None,:])
        b=(np.arange(8)//(2**j))%2
        table*=1.0+b[None,:]*(k*b[:,None]-2.0)
    df=table[7]*384.0
    prior,proj=_prior(df)
    cov=prior.copy()
    noise=np.ones(15)*47.0
    ii=np.arange(15)
    counts=(1,12,8,96,4,48,32,384)
    for step in range(6):
        prec=np.array([_inverse(c+np.eye(15)*noise) for c in cov])
        if len(holes):
            q=(table @ prec.reshape(8,-1)).reshape(8,15,15)
            inv=_inverse(q[mask,pairs[:,None],pairs[None,:]])
            rhs=sum(_apply(prec[t],given[t],t) for t in range(8))
            grid[holes]=-(inv @ rhs.reshape(5760,2)[holes])
            missing=_missing(inv,mask,bounds,table)
            inv=()
        else:
            missing=np.zeros((8,15,15))
        parts=_split(grid)
        change=np.zeros(15)
        raw=cov.copy()
        for t in range(8):
            x=(parts[t]*np.sqrt(weights)).reshape(15,-1)
            m=((x @ x.T)*(384.0/counts[t])+missing[t])/df[t]
            delta=prec[t] @ m @ prec[t]-prec[t]
            change+=df[t]*delta[ii,ii]/384.0
            if t:
                a=cov[t]+cov[t] @ delta @ cov[t]
                raw[t]=0.5*(a+a.T)
        cov,activity=_pool(raw,prior,proj,df)
        noise=np.clip(noise+1.1*noise*noise*change,3.0,750.0)
        noise=0.985*noise+0.015*noise.mean()
    modes=_modes(parts,cov,noise,df,weights,activity)
    cov*=df[:,None,None]/384.0
    return cov,modes,noise

def _tables(cov,modes):
    u=np.arange(32*len(cov[0]))
    p,b,s=u//32,(u//4)%8,u%4
    kb=modes[1][b[:,None],b[None,:]]
    ks=modes[2][s[:,None],s[None,:]]
    z=np.zeros((2,len(u),len(u)))
    for t in range(8):
        r=cov[t][p[:,None],p[None,:]]
        if (t//2)%2:
            r*=kb
        if t//4:
            r*=ks
        z[t%2]+=r
    return z

def _kernel(x,train,tab,ligand):
    a,b=x[:,0,None],train[None,:,0]
    r=tab[1,a,b]
    r*=ligand[x[:,1,None],train[None,:,1]]
    r+=tab[0,a,b]
    return r

def _factor(train,tab,ligand,nugget):
    n=len(train)
    a=np.zeros((n,n)).T
    for i in range(0,n,192):
        a[:,i:i+192]=_kernel(train[i:i+192],train,tab,ligand).T
    j=np.arange(n)
    a[j,j]+=nugget
    return la.cho_factor(a,lower=True,overwrite_a=True,check_finite=False)

def _residuals(train,tab,ligand,noise,targets):
    f=_factor(train,tab,ligand,noise)
    coef=la.cho_solve(f,targets,check_finite=False)
    t=la.solve_triangular(f[0],np.eye(len(train)).T,lower=True,
                          overwrite_b=True,check_finite=False)
    t*=t
    return coef,t.sum(axis=0)

def _variances(train,targets,coef,diag,weights,scale,center,noise):
    c,l=train[:,0],train[:,1]
    p,b,s=c//32,(c//4)%8,c%4
    mu=(targets[:,1]-coef[:,1]/diag)*scale[1]+center[1]
    region=np.clip(mu/10.0,0.0,9.0).astype(np.int64)
    err=((coef*coef) @ weights)/diag
    clipped=np.minimum(err,9.0)
    avg=max(1.e-6,clipped.mean())
    profile=np.ones(len(c))*avg
    groups=(p,region,l,b,s,l*4+s,b*4+s,p*4+s,(p//3)*12+l)
    for j,g in enumerate(groups):
        pseudo=45.0 if j<5 else 78.0
        scaled=clipped/profile
        ratio=np.zeros(int(g.max())+1)
        for i in range(len(ratio)):
            use=g==i
            ratio[i]=(scaled[use].sum()+pseudo)/(use.sum()+pseudo)
        profile*=ratio[g]
    nugget=noise[p]*np.clip(profile/avg,0.30,3.5)**0.9
    unusual=np.maximum(err/np.maximum(profile,0.08)-9.0,0.0)
    nugget*=np.minimum(1.0+0.09*unusual,7.0)
    v=np.minimum(coef[:,0]**2/diag,10.0)/diag
    variance=np.zeros(15)
    for i in range(15):
        use=p==i
        variance[i]=(v[use].sum()+18.0*v.mean())/(use.sum()+18.0)
    return nugget,np.exp(-1.2*variance*scale[0]**2/(2.0*53.0**2))

def _detection(x,y,modes):
    n=len(x)
    c=x[:,0]
    p=c//32
    blocks=[np.ones((n,n))]
    for u,k in zip((x[:,1],(c//4)%8,c%4),modes):
        w=k[u[:,None],u[None,:]]
        blocks=blocks+[a*w for a in blocks]
    same=p[:,None]==p[None,:]
    mat=np.array(blocks+[a*same for a in blocks[:7]]+[np.eye(n)]).reshape(16,-1)
    v=np.array([0.7,.018,.008,.008,.018,.02,.008,.01,
                .05,.02,.01,.01,.02,.03,.01,.09])
    for j in range(6):
        inv=_inverse((v @ mat).reshape(n,n))
        a=inv @ y
        if j<5:
            g=mat @ (a[:,None]*a[None,:]).reshape(-1)
            h=mat @ inv.reshape(-1)
            v[1:]*=np.clip((g+1.0/v)/(h+1.0/v),0.2,4.0)[1:]
    cov=v[:8,None,None]*np.ones((8,3,3))
    cov[:7]+=v[8:15,None,None]*np.eye(3)
    return cov,a

def fit(X,y):
    train,ids=_codes(X)
    p=train[:,0]//32
    targets=np.array([_transform(y),y]).T.copy()
    center=targets.mean(axis=0)
    scale=np.maximum(targets.std(axis=0)/28.0,1.e-7)
    targets=(targets-center)/scale
    weights=np.array([0.65,0.35])
    cov,modes,noise=_structure(ids,targets,weights)
    ii=np.arange(15)
    signal=cov[1:,ii,ii].sum(axis=0)
    blend=0.30+0.45*signal/(signal+1.5*noise)
    tab=_tables(cov,modes)
    coef,diag=_residuals(train,tab,modes[0],noise[p],targets)
    nugget,correction=_variances(train,targets,coef,diag,weights,scale,center,noise)
    alpha=np.zeros((len(y),3))
    f=_factor(train,tab,modes[0],nugget)
    alpha[:,:2]=la.cho_solve(f,targets,check_finite=False)
    pos=y>0.01
    rev=p<3
    gate=np.zeros(3)
    det=()
    if pos.sum() and rev.sum() and pos[rev].sum()<rev.sum():
        det=_detection(train[rev],pos[rev]*1.0,modes)
        f=_factor(train[pos],tab,modes[0],0.9*nugget[pos])
        alpha[pos,2]=la.cho_solve(f,y[pos],check_finite=False)
        for i in range(3):
            z=y[p==i]
            a=z[z>0.01]
            n=len(z)-len(a)
            if len(a) and n:
                r=n*len(a)*a.mean()**2/max(1.e-8,(len(z)*z.std())**2)
                gate[i]=0.75*np.sqrt(min(1.0,r))*n/(n+5.0)
    return (cov,modes,alpha,center,scale,correction,blend,gate,det),(),(train,)

def predict(state,X):
    learned,buffers,examples=state
    cov,modes,alpha,center,scale,correction,blend,gate,det=learned
    train=examples[0]
    tab=_tables(cov,modes)
    query,ids=_codes(X)
    out=np.zeros(len(query))
    if len(det):
        dtab=_tables(det[0],modes)
        rev=train[train[:,0]<96]
    for i in range(0,len(query),192):
        x=query[i:i+192]
        p=x[:,0]//32
        v=_kernel(x,train,tab,modes[0]) @ alpha
        mu=v[:,:2]*scale+center
        curved=52.0+53.0*correction[p]*_reverse(mu[:,0])
        z=blend[p]*curved+(1.0-blend[p])*mu[:,1]
        r=p<3
        if len(det) and r.sum():
            prob=_kernel(x[r],rev,dtab,modes[0]) @ det[1]
            h=np.clip(prob,0.0,1.0)*np.clip(v[r,2],0.0,100.0)
            z[r]+=gate[p[r]]*(h-z[r])
        out[i:i+192]=z
    return np.clip(out,0.0,100.0)
