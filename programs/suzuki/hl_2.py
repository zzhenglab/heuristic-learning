def moment(R, dims, i, U, V):
    t = dims[i]
    a = [i]+[j for j in range(3) if j!=i]
    b = a + [j+3 for j in a]
    W = R.reshape(dims+dims).transpose(b).reshape(t,-1,t,R.shape[0]//t)
    H = np.kron(la.inv(U),la.inv(V))
    return (W.transpose(0,2,1,3).reshape(t*t,-1) @ H.ravel()).reshape(t,t)

def corr(R):
    d = np.sqrt(np.diag(R))
    return R/d[:,None]/d[None,:]

def design(I):
    return I//48,(I//4)%12,I%4

def fit(X,y):
    pairs = sorted(set((X[:,0]*4+X[:,1]).tolist()))
    ix = np.zeros(28,dtype=int)
    for j,k in enumerate(pairs):
        ix[k] = j
    c = ix[X[:,0]*4+X[:,1]]*48 + X[:,2]*4 + X[:,4]
    n = len(pairs)*48
    h = c*8 + X[:,3]
    A = np.bincount(h,weights=y,minlength=n*8).reshape(n,8)
    H = np.bincount(h,minlength=n*8).reshape(n,8)
    N = H.sum(axis=1)
    O = np.where(N>0)[0]
    M = A.sum(axis=1)/np.maximum(N,1)
    p,l,s = design(np.arange(n))
    z = np.array(pairs)[p]
    q = 1.0*(z[:,None]//4==z[None,:]//4)
    a = 1.0*(z[:,None]%4==z[None,:]%4)
    e = q*a
    f = 1.0*(l[:,None]==l[None,:])
    g = 1.0*(s[:,None]==s[None,:])
    dims = (len(pairs),12,4)
    r = np.array(pairs)
    A0 = 0.4 + 0.19*(r[:,None]//4==r[None,:]//4) + 0.16*(r[:,None]%4==r[None,:]%4) + 0.25*np.eye(dims[0])
    B0 = 0.55 + 0.45*np.eye(12)
    C0 = 0.7 + 0.3*np.eye(4)
    U,V,W = A0,B0,C0
    m = y.mean()
    G = 55+70*q+60*a+32*e+31*f+14*g+11*f*g+8*q*f+8*a*g
    noise = 90/N[O]+4
    resid = noise.copy()
    for it in range(28):
        K = 500*np.kron(U,np.kron(V,W))
        J = K + G
        F = la.cholesky(J[O,:][:,O]+np.diag(resid),lower=True)
        alpha = la.cho_solve((F,True),M[O]-m)
        Hinv = la.solve_triangular(F,np.eye(len(F)),lower=True)
        vv = resid + resid**2 * (alpha**2 - (Hinv*Hinv).sum(axis=0))
        sc = (np.bincount(p[O],weights=vv/noise)+6)/(np.bincount(p[O])+6)
        resid = 0.35*resid + 0.65*noise*sc[p[O]]
        Z = la.solve_triangular(F,K[O,:],lower=True)
        T = Z.T @ la.solve_triangular(F,M[O]-m,lower=True)
        R = (K - Z.T@Z + T[:,None]*T[None,:])/500
        u = (moment(R,dims,0,V,W) + 3*A0)/(48+3)
        v = (moment(R,dims,1,U,W) + 5*B0)/(4*dims[0]+5)
        w = (moment(R,dims,2,U,V) + 18*C0)/(12*dims[0]+18)
        U,V,W = 0.35*U+0.65*u,0.35*V+0.65*v,0.35*W+0.65*w
    T = m + J[:,O] @ la.cho_solve((F,True),M[O]-m)
    menu = J[:,O]
    chol = F
    U0 = 0.36 + 0.12*(r[:,None]//4==r[None,:]//4) + 0.24*(r[:,None]%4==r[None,:]%4) + 0.18*corr(U) + 0.1*np.eye(dims[0])
    V0 = 0.54 + 0.20*corr(V) + 0.26*np.eye(12)
    W0 = 0.56 + 0.16*corr(W) + 0.28*np.eye(4)
    U,V,W = U0,V0,W0
    mu = np.clip(T,0,100)
    scale = np.sqrt((mu*(100-mu)+420)/2300)
    Y = (A-H*M[:,None])[O]/scale[O,None]
    D = np.zeros((n,8))
    for it in range(12):
        K = 115*np.kron(U,np.kron(V,W))
        F = la.cholesky(K[O,:][:,O]+np.diag(360/N[O]),lower=True)
        Z = la.solve_triangular(F,K[O,:],lower=True)
        C = Y+(1-H[O])*D[O]
        C = C-C.mean(axis=1,keepdims=True)
        D = Z.T @ la.solve_triangular(F,C,lower=True)
        R = (K - Z.T@Z + (D@D.T)/7)/115
        u = (moment(R,dims,0,V,W)+5*U0)/(48+5)
        v = (moment(R,dims,1,U,W)+6*V0)/(4*dims[0]+6)
        w = (moment(R,dims,2,U,V)+15*W0)/(12*dims[0]+15)
        U,V,W = 0.35*U+0.65*u,0.35*V+0.65*v,0.35*W+0.65*w
    G = (C.T@C)/(len(O)-1)
    vals, vec = la.eigh(G)
    strength = np.maximum(vals-40, 0)
    strength = 0.22 + 0.78*strength/np.maximum(strength.sum()/7,1)
    scores = C@vec
    for j in range(8):
        L = K[O,:][:,O]+np.diag(360/(strength[j]*N[O]))
        scores[:,j] = la.solve(L,scores[:,j],assume_a='pos')
    D = (K[:,O]@scores)@vec.T
    D -= D.mean(axis=1,keepdims=True)
    D = D*scale[:,None]
    obs = M[O] - (D[O]*H[O]).sum(axis=1)/N[O]
    T = m + menu @ la.cho_solve((chol,True),obs-m)
    E,F,G = la.svd(D,full_matrices=False)
    return (T,E[:,:7]*F[:7],G[:7,:].copy()),(ix,),()

def predict(state,X):
    (T,U,V),(ix,),_ = state
    c = ix[X[:,0]*4+X[:,1]]*48+X[:,2]*4+X[:,4]
    return T[c] + np.sum(U[c]*V.T[X[:,3]],axis=1)
