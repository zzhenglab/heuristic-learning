import numpy as np

def _basis():
    h = LEVELS[3]
    g = np.unique([s[0] for s in h],return_inverse=True)[1]
    f = np.unique([s[s.index("1"):] for s in h],return_inverse=True)[1]
    l,b,x = np.indices((len(LEVELS[0]),len(LEVELS[2]),len(h))).reshape(3,-1)
    n = len(l)
    U = np.ones((n,1))
    group = np.zeros(1,dtype=np.int64)
    pattern = np.zeros((n,n),dtype=np.int64)
    dims,fields = [],[]
    for z in (l,b,g[x],f[x]):
        k = int(np.max(z))+1
        dims.append(k)
        fields.append(np.eye(k)[z])
        A = np.zeros((k,k))
        A[:,0] = 1.0/np.sqrt(k)
        for j in range(1,k):
            v = 1.0/np.sqrt(j*(j+1.0))
            A[:j,j] = v
            A[j,j] = -j*v
        U = (U[:,:,None]*A[z,None,:]).reshape(n,-1)
        group = (2*group[:,None]+(np.arange(k)>0)).ravel()
        pattern = 2*pattern+(z[:,None]==z[None,:])
    r = np.bincount(group)
    rep = np.unique(pattern.ravel(),return_index=True)[1]
    i,j = np.unravel_index(rep,pattern.shape)
    T = np.empty((len(r),len(r)))
    for s in range(len(r)):
        V = U[:,group==s]
        T[s] = np.sum(V[i]*V[j],axis=1)
    return U,group,r,pattern,T,tuple(dims),np.hstack(fields)

def _pool(Y,mask):
    n,p = Y.shape
    eye = np.eye(p)
    mu = Y.sum(axis=0)/np.maximum(mask.sum(axis=0),1)
    v = max(np.var(Y[mask]),1.e-5)
    C = v*(0.72*np.ones((p,p))+0.28*eye)
    M = Y.copy()
    parts = []
    for i in range(n):
        a = np.flatnonzero(mask[i])
        b = np.flatnonzero(~mask[i])
        if len(b):
            parts.append((i,a,b,np.ix_(a,a),np.ix_(a,b),np.ix_(b,b)))
    for step in range(17):
        W = np.zeros((p,p))
        for i,a,b,aa,ab,bb in parts:
            if len(a):
                K = np.linalg.solve(C[aa],C[ab])
                M[i,b] = mu[b]+(Y[i,a]-mu[a])@K
                W[bb] += C[bb]-C[ab].T@K
            else:
                M[i] = mu
                W += C
        mu = M.mean(axis=0)
        D = M-mu
        C = (D.T@D+W)/n
        e,V = np.linalg.eigh(0.5*(C+C.T))
        q = max(np.mean(e[:p*3//5]),1.e-6)
        e = np.maximum(e,0.18*q)
        e += 0.11*(q-np.minimum(e,2.0*q))
        C = (V*e)@V.T+1.e-7*eye
    return M,W/n

def _mom(E,group,r,M):
    Z = E@M
    S = np.empty((len(r),M.shape[1],M.shape[1]))
    for s in range(len(r)):
        z = Z[group==s]
        S[s] = z.T@z
    return S

def _cov(S,r):
    p = S.shape[-1]
    C = S[1:].sum(axis=0)/(r.sum()-1)
    e,V = np.linalg.eigh((C+C.T)*0.5)
    e = np.maximum(e,1.e-7)
    q = max(0.91*np.mean(e[:p*3//5]),1.e-5)
    bits = ((np.arange(len(r))[:,None]>>np.arange(4))&1).astype(float)
    order = bits.sum(axis=1)
    B = (V.T@S@V)/r[:,None,None]
    d = np.maximum(np.diagonal(B,axis1=1,axis2=2),1.e-8)
    pool = np.empty_like(B)
    A = bits.copy()
    for k in range(5):
        use = order==k
        w = r[use]/r[use].sum()
        pool[use] = np.sum(B[use]*w[:,None,None],axis=0)
        A[use] -= w@A[use]
    pd = np.maximum(np.diagonal(pool,axis1=1,axis2=2),1.e-8)
    w = r/(r+4.0)
    target = np.log((d+0.75*q)/(pd+0.75*q))
    coef = np.linalg.solve(A.T@(w[:,None]*A)+0.52*np.eye(4),
                           A.T@(w[:,None]*target))
    factor = np.exp(np.clip(A@coef,-1.5,1.5))
    prior = 0.985*pd*factor+0.015*e
    corr = B/np.sqrt(d[:,:,None]*d[:,None,:])
    dist = np.abs(bits[:,None]-bits[None,:]).sum(axis=2)
    weights = (0.32**dist)*w[None,:]
    weights[:,0] = 0.0
    np.fill_diagonal(weights,0.0)
    weights /= np.maximum(weights.sum(axis=1,keepdims=True),1.e-8)
    nearby = (weights@corr.reshape(len(r),-1)).reshape(B.shape)
    cov = np.empty_like(S)
    cov[0] = 2.0*C+(12.0*q+1.0)*np.eye(p)
    rel = np.maximum(0.0,1.0-0.68*q/e)
    for s in range(1,len(r)):
        a = (r[s]*d[s]+5.0*prior[s])/(r[s]+5.0)
        a = np.maximum(0.70*q,q+rel*(a-q))
        signal = np.sqrt(np.maximum(a-0.55*q,0.0))
        w = r[s]/(r[s]+9.5)
        R = w*corr[s]+0.36*(1.0-w)*nearby[s]
        R += 0.16*(1.0-w)*pool[s]/np.sqrt(pd[s,:,None]*pd[s,None,:])
        R *= signal[:,None]*signal[None,:]
        R += np.diag(a-np.diag(R))
        cov[s] = V@R@V.T
    return 0.5*(cov+cov.transpose(0,2,1)),q

def _apply(Z,P):
    return np.einsum("ij,ijk->ik",Z,P)

def _core(M,S,i,j,H):
    n,p = M.shape
    C = S[1:].sum(axis=0)/(n-1)
    e,V = np.linalg.eigh(0.5*(C+C.T))
    e = np.maximum(e,1.e-7)
    q = max(np.mean(e[:p*3//5]),1.e-5)
    wt = np.maximum(e-0.80*q,0.0)/(e+q)**2
    W = (V*wt)@V.T
    R = M@W@M.T
    if len(i):
        pair = i[:,None]*n+i[None,:]
        weights = H*W[j[:,None],j]
        R += np.bincount(pair.ravel(),weights=weights.ravel(),
                         minlength=n*n).reshape(n,n)
    return 0.5*(R+R.T)

def _shear(Z,group,dims,degree):
    grid = np.arange(len(Z)).reshape(dims)
    J = np.zeros_like(Z)
    c,d,cap = ((0.69,0.17,0.77),(0.61,0.085,0.72),(0.16,0.0,0.38))[degree-1]
    for s in range(1,15):
        axes = tuple(k for k in range(4) if (s>>k)&1)
        if len(axes)!=degree:
            continue
        g = np.moveaxis(grid,axes,tuple(range(degree)))
        parent = g[(0,)*degree].ravel()
        children = g[(slice(1,None),)*degree].reshape(-1,len(parent))
        rows = np.vstack((parent,children))
        keys = group[parent]
        records = []
        common = np.zeros(len(children))
        total = 0.0
        for key in np.unique(keys):
            if key==0:
                continue
            ix = rows[:,keys==key]
            B = Z[ix[:,None,:],ix[None,:,:]].mean(axis=2)
            u = max(np.trace(B[1:,1:])/len(children),1.e-9)
            t = max(B[0,0],1.e-9)
            cross = B[1:,0]/np.sqrt(u*t)
            w = np.sqrt(ix.shape[1])
            common += w*cross
            total += w
            records.append((ix,cross,min(np.sqrt(u/t),1.3)))
        common /= max(total,1.e-9)
        for ix,cross,ratio in records:
            beta = ratio*(c*common+d*cross)
            beta /= max(1.0,np.sqrt(beta@beta)/cap)
            J[ix[1:],ix[0][None,:]] = beta[:,None]
    return J

def _structure(U,group,ranks,dims,R):
    n = len(U)
    Z = U.T@R@U
    J = _shear(Z,group,dims,1)
    J2 = J@J
    J3 = J2@J
    D = np.eye(n)-J+0.5*J2-J3/6.0
    G = U@(np.eye(n)+J+0.5*J2+J3/6.0)
    for degree in (2,3):
        K = _shear(D@Z@D.T,group,dims,degree)
        D = D-K@D
        G = G+G@K
    E = D@U.T
    Z = D@Z@D.T
    digits = np.indices(dims).reshape(len(dims),-1).T
    pools = {}
    blocks = []
    for s in range(1,len(ranks)):
        ind = np.flatnonzero(group==s)
        r = len(ind)
        active = np.flatnonzero(digits[ind[0]])
        B = Z[np.ix_(ind,ind)]
        B = (B+B.T)*0.5+1.e-9*np.eye(r)
        B *= r/max(np.trace(B),1.e-10)
        blocks.append((ind,active,B))
        shape = tuple(dims[m]-1 for m in active)
        grid = np.arange(r).reshape(shape)
        for k,m in enumerate(active):
            for a in range(k+1):
                axes = (k,) if a==k else (a,k)
                key = tuple(active[t] for t in axes)
                size = shape[k] if a==k else shape[k]*shape[a]
                idx = np.moveaxis(grid,axes,tuple(range(len(axes)))).reshape(size,-1)
                A = B[idx[:,None,:],idx[None,:,:]].mean(axis=2)
                pools[key] = pools.get(key,0.0)+np.sqrt(r)*A
    for key in pools:
        B = pools[key]
        B *= len(B)/max(np.trace(B),1.e-10)
        if len(key)==1:
            pools[key] = 0.90*B+0.10*np.eye(len(B))
    strength = np.ones(n)
    for ind,active,B in blocks:
        K = np.ones((1,1))
        for m in active:
            K = np.kron(K,pools[(m,)])
        pair = np.zeros_like(K)
        num = 0
        for k,m in enumerate(active):
            for a in active[:k]:
                idx = (digits[ind,a]-1)*(dims[m]-1)+digits[ind,m]-1
                V = pools[(a,m)][np.ix_(idx,idx)]
                for t in active:
                    if t!=a and t!=m:
                        z = digits[ind,t]-1
                        V *= pools[(t,)][np.ix_(z,z)]
                pair += V
                num += 1
        if num:
            K = 0.44*K+0.56*pair/num
        K = 0.83*K+0.17*B
        e,V = np.linalg.eigh(0.5*(K+K.T))
        e = np.clip(e,0.20,3.9)
        strength[ind] = e/np.mean(e)
        G[:,ind] = G[:,ind]@V
        E[ind] = V.T@E[ind]
    return E,G,strength

def _missing(E,P,i,loc):
    D = np.empty((len(i),len(i)))
    Q = [E[:,i[v]].T for v in loc]
    for a,u in enumerate(loc):
        for b in range(a+1):
            v = loc[b]
            B = (Q[a]*P[:,a,b])@Q[b].T
            D[np.ix_(u,v)] = B
            if b!=a:
                D[np.ix_(v,u)] = B.T
    return D

def _uncertainty(E,H,i,loc):
    n,p = len(E),len(loc)
    C = np.empty((n,p,p))
    Q = [E[:,i[v]] for v in loc]
    for a,u in enumerate(loc):
        for b in range(a+1):
            B = H[np.ix_(u,loc[b])]
            C[:,a,b] = np.sum((Q[a]@B)*Q[b],axis=1)
            C[:,b,a] = C[:,a,b]
    return C

def _inv(D):
    n = len(D)
    if n<=450:
        return np.linalg.inv(D)
    h = n//2
    A = _inv(D[:h,:h])
    T = A@D[:h,h:]
    B = _inv(D[h:,h:]-D[h:,:h]@T)
    F = T@B
    H = np.empty_like(D)
    H[:h,:h] = A+F@T.T
    H[:h,h:] = -F
    H[h:,:h] = -F.T
    H[h:,h:] = B
    return H

def _project(H,ix,T,p):
    a = np.bincount(ix.ravel(),weights=H.ravel(),minlength=len(T)*p*p)
    return (T@a.reshape(len(T),-1)).reshape(len(T),p,p)

def _drift(M,scale,fields,U,group,E,P,q,H,i,j):
    n,p = M.shape
    z = (M*scale).mean(axis=1)
    z = (z-z.mean())/max(z.std(),1.e-6)
    B = M-M.mean(axis=0)
    B -= np.outer(z,z@B)/n
    e,V = np.linalg.eigh(B.T@B/n)
    R = B@V[:,-2:]/np.sqrt(np.maximum(e[-2:],q))
    w = R[:,1]
    F0 = np.column_stack((0.75*z*z,z[:,None]*fields))
    F1 = np.column_stack((0.58*w[:,None]*fields,0.42*R[:,0,None]*fields[:,4:7],
                          0.35*z*w,0.25*w*w))
    F = np.hstack((F0,F1))
    main = U[:,(group&(group-1))==0]
    F -= main@(main.T@F)
    v = z-main@(main.T@z)
    F -= np.outer(v,v@F)/(v@v+1.e-8)
    R -= main@(main.T@R)
    R -= np.outer(v,v@R)/(v@v+1.e-8)
    A = F[:,F0.shape[1]:]
    A -= R@np.linalg.solve(R.T@R+1.e-6*np.eye(2),R.T@A)
    D = E@F
    k = D.shape[1]
    L = (D[:,:,None]*D[:,None,:]).reshape(n,-1).T@P.reshape(n,-1)
    L = L.reshape(k,k,p,p).transpose(0,2,1,3).reshape(k*p,k*p)
    L += (12.0/q)*np.eye(k*p)
    work = M.copy()
    for h in range(2):
        rhs = D.T@_apply(E@work,P)
        beta = np.linalg.solve(L,rhs.ravel()).reshape(k,p)
        drift = F@beta
        if h==0 and len(i):
            u = (E.T@_apply(D@beta,P))[i,j]
            work[i,j] += H@u
    return drift

def fit(X,y):
    U,group,r,pattern,T,dims,fields = _basis()
    n,p = len(U),len(LEVELS[1])
    c = (X[:,0]*len(LEVELS[2])+X[:,2])*len(LEVELS[3])+X[:,3]
    a = X[:,1]
    Y = np.zeros((n,p))
    mask = np.zeros((n,p),dtype=bool)
    y0 = np.clip(y,0.0,100.0)
    Y[c,a] = np.sqrt(y0+1.5)-0.32*np.sqrt(101.5-y0)
    mask[c,a] = True
    center = np.mean(Y[mask])
    Y[mask] -= center
    M,W0 = _pool(Y,mask)
    S = _mom(U.T,group,r,M)+r[:,None,None]*W0
    i,j = np.where(~mask)
    loc = [np.flatnonzero(j==a) for a in range(p)]
    variance = np.zeros(p)
    scale = np.ones(p)
    H = np.empty((0,0))
    W = np.zeros_like(S)
    ix = pattern[i[:,None],i]*(p*p)
    ix += j[:,None]*p
    ix += j[None,:]
    Z0 = U.T@Y
    count = np.maximum(mask.sum(axis=0),1)
    for step in range(4):
        outer = scale[:,None]*scale[None,:]
        cov,q = _cov(S/outer,r)
        P = np.linalg.inv(cov)/outer
        if len(i):
            entries = (T.T@P.reshape(len(r),-1)).ravel()
            H = _inv(entries[ix])
            rhs = -(U@_apply(Z0,P[group]))[i,j]
            M[i,j] = H@rhs
            W = _project(H,ix,T,p)
            S = _mom(U.T,group,r,M)+W
        score = U@_apply(U.T@M,P[group])
        marginal = r[:,None,None]*P-P@W@P
        nominal = np.maximum(np.diag(marginal.sum(axis=0))/count,1.e-8)
        rate = np.sum(score*score*mask,axis=0)/(count*nominal)
        avg = max(np.mean(rate),1.e-6)
        rate = np.clip(rate/avg,0.35,2.8)
        scale *= rate**(0.0,0.25,0.22,0.19)[step]
    std = np.abs(score)/np.sqrt(nominal*avg)/rate**0.35
    tail = np.maximum(1.0-2.75/np.maximum(std,1.e-8),0.0)
    residual = 0.58*tail*score*mask/nominal
    adjusted = (Y-residual)/scale
    M = (M-residual)/scale
    W = W/scale[:,None]/scale[None,:]
    H = H/scale[j,None]/scale[None,j]
    A = (np.arange(len(r))[:,None]==group[None,:]).astype(float)
    for step in range(5):
        S = _mom(U.T,group,r,M)+W
        R = _core(M,S,i,j,H)
        E,G,strength = _structure(U,group,r,dims,R)
        S = _mom(E,group,r,M)
        if len(i):
            C = _uncertainty(E,H,i,loc)
            S += (A@C.reshape(n,-1)).reshape(S.shape)
        cov,q = _cov(S,r)
        floor = 0.60*q*np.eye(p)
        P = np.linalg.inv(floor+strength[:,None,None]*(cov[group]-floor))
        if step==4:
            drift = _drift(M,scale,fields,U,group,E,P,q,H,i,j)
            adjusted -= drift*mask
        if len(i):
            D = _missing(E,P,i,loc)
            rhs = -(E.T@_apply(E@adjusted,P))[i,j]
            if step<4:
                H = _inv(D)
                M[i,j] = H@rhs
                W = _project(H,ix,T,p)
                vh = np.diag(H)*scale[j]**2
                variance = np.bincount(j,weights=vh,minlength=p)+8.0*np.mean(vh)
                variance /= np.bincount(j,minlength=p)+8.0
            else:
                adjusted[i,j] = np.linalg.solve(D,rhs)
            del D
    Z = E@adjusted
    coef = (Z-0.46*q*_apply(Z,P)+E@drift)*scale
    return (coef,G,float(center),variance),(),0

def _inverse(t):
    t = np.clip(t,np.sqrt(1.5)-0.32*np.sqrt(101.5),
                np.sqrt(101.5)-0.32*np.sqrt(1.5))
    x = (t+0.32*np.sqrt(np.maximum(0.0,103.0*1.1024-t*t)))/1.1024
    return np.clip(x*x-1.5,0.0,100.0)

def predict(state,X):
    (coef,G,center,variance),_,_ = state
    c = (X[:,0]*len(LEVELS[2])+X[:,2])*len(LEVELS[3])+X[:,3]
    a = X[:,1]
    t = center+np.sum(G[c]*coef.T[a],axis=1)
    shift = np.sqrt(2.0*np.maximum(variance[a],0.0))
    return 0.5*_inverse(t)+0.25*(_inverse(t-shift)+_inverse(t+shift))
