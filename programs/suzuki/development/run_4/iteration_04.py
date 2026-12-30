def _menus(X):
    q=X[:,0]
    r=X[:,1]
    p=np.where(q<3,q,3*(q-2)+r-(r>2))
    u,ix=np.unique((p*12+X[:,2])*4+X[:,4],return_inverse=True)
    return np.column_stack((u//48,(u//4)%12,u%4)),ix

def _norm(C):
    C=(C+C.T)*0.5
    C=C-C.mean(axis=0)
    C=C-C.mean(axis=1)[:,None]
    return C*(len(C)/max(1.e-12,np.trace(C)))

def _same(a):
    a=np.array(a)
    return (a[:,None]==a[None,:])*1.

def _priors(T):
    q=[0,1,2]+[i for i in range(3,7) for j in range(3)]
    r=[2]*3+[0,1,3]*4
    b=[0,1,2]+[1,2,0]*4
    P=(.19*np.eye(15)+.41*_same(q)+.23*_same(r)
       +.09*_same(b)+.08*_same([i==0 for i in b]))
    a=np.array([.83]*3+[1.]*12)
    P=T@(P*a[:,None]*a[None,:])@T
    L=(.64*np.eye(12)
       +.19*_same([0,0,1,2,3,3,0,4,4,5,5,5])
       +.10*_same([0,0,1,2,3,3,0,2,2,3,3,0])
       +.07*_same([0,1,2,1,3,3,1,0,0,4,4,4]))
    S=.88*np.eye(4)+.12*_same([0,0,1,2])
    return [_norm(P),_norm(L),_norm(S)]

def _init(C,prior,O):
    H,v,n=prior
    P=[O@H[j]@O.T+v[j]*C[0] for j in range(4)]
    return (P,C[1],C[2],np.ones(15)*n)

def _features(x,z,par):
    P,L,S,n=par
    p=[A[x[:,0,None],z[None,:,0]] for A in P]
    return p,L[x[:,1,None],z[None,:,1]],S[x[:,2,None],z[None,:,2]]

def _kernel(F):
    p,l,s=F
    return p[0]+p[1]*l+s*(p[2]+p[3]*l)

def _inverse(K):
    return la.cho_solve(la.cho_factor(K),np.eye(len(K)))

def _coeff(A,B,Y):
    m=Y.mean(axis=1)
    d=(Y-m[:,None,:]).reshape(len(Y),16)
    return A@m,(B@d).reshape(len(Y),8,2)

def _missing(A,B,Y,i,j):
    n=len(Y)
    H=(j[:,None]==j[None,:])*1.-.125
    R=_inverse(A[i[:,None],i]/64.+H*B[i[:,None],i])
    a,d=_coeff(A,B,Y)
    Y[i,j]-=R@(a[i]/8.+d[i,j])
    loc=(i[:,None]*n+i[None,:]).ravel()
    U=np.bincount(loc,weights=R.ravel(),minlength=n*n).reshape(n,n)
    V=np.bincount(loc,weights=(R*H).ravel(),minlength=n*n).reshape(n,n)
    return U/64.,V

def _update(par,prior,C0,other,F,W,Z,m,O,U,T):
    P,L,S,noise=par
    p,l,s=F
    H0,v0,n0=prior
    fs=[1.,l,s,l*s]
    df=[1.,11.,3.,33.]
    eff=1.
    if m>1:
        eff=2.5
    E=[]
    vv=[]
    pool=(9.*C0[0]+5.*other[0])/eff**.4
    for j in range(4):
        R=Z[0].T@(W*fs[j])@Z[0]
        A=P[j]+(P[j]@R@P[j])/(m*df[j])
        A=(A+A.T)*.5
        E.append(A)
        D=T@A@T
        v=max(1.e-5,np.trace(D)/15.)
        vv.append(v)
        pool=pool+df[j]*D/v
    C=_norm(pool)
    P1=[]
    for j in range(4):
        k=eff*df[j]
        h=[3.,2.5,2.,4.][j]
        H=(k*(U@E[j]@U.T)+h*H0[j])/(k+h)
        v=(k*vv[j]+1.2*v0[j])/(k+1.2)
        w=k/(k+17.)
        if j==0 and m==1:
            H=H0[j]
            w=0.
        A=(1.-w)*(O@H@O.T+v*C)+w*E[j]
        P1.append(.16*P[j]+.84*A)
    shapes=[C]
    for j in range(1,3):
        if j==1:
            A=L
            f=p[1]+s*p[3]
            k=60.
        if j==2:
            A=S
            f=p[2]+l*p[3]
            k=180.
        R=Z[j].T@(W*f)@Z[j]
        D=k*A+(A@R@A)/m
        D=D+(10.*C0[j]+6.*other[j])/eff**.4
        shapes.append(_norm(.18*A+.82*_norm(D)))
    r=9./eff**.4
    target=.48*n0+.52*noise.mean()
    delta=noise*noise*(Z[0].T@np.diag(W))/m
    n1=noise+.75*(delta+r*(target-noise))/(Z[0].sum(axis=0)+r)
    return (P1,shapes[1],shapes[2],np.maximum(n1,.05)),shapes

def _root(A):
    d,V=la.eigh((A+A.T)*.5)
    return (V*np.sqrt(np.maximum(d,0.)))@V.T

def _kron(a,b):
    c=a[:,None,:,None]*b[None,:,None,:]
    return c.reshape(len(a)*len(b),-1)

def _joint(par,x,a,d,mix):
    f=np.zeros((15,12,4,8,2))
    f[x[:,0],x[:,1],x[:,2]]=d+a[:,None,:]/8.
    f=f.reshape(180,32,2)
    H=np.eye(8)-.125
    L=[_root(p[1]) for p in par]
    S=[_root(p[2]) for p in par]
    T=[np.ones((32,1)),_kron(S[0],np.ones((8,1))),
       _kron(np.ones((4,1)),H),_kron(S[1],H)]
    dims=[1.,3.,7.,21.]
    G=[np.zeros((480,480)) for i in range(4)]
    for g in range(2):
        P=[_root(par[i//2][0][g+2*(i%2)]) for i in range(4)]
        for lo,hi,wt in [(0,15,.48),(0,3,.52),(3,15,.52)]:
            A=[p[:,lo:hi] for p in P]
            U=[]
            reg=[]
            nu=13.
            if g==1:
                nu=44.
                if hi==3:
                    nu=21.
            for i in range(4):
                B=np.ones((12,1))
                if g==1:
                    B=L[i//2]
                R=_kron(A[i],B)
                Z=np.concatenate([math.sqrt(mix[j])*(R.T@f[:,:,j]@T[i])
                                  for j in range(2)],axis=0)
                scale=nu+(Z*Z).sum()/dims[i]
                U.append((T[i]@Z.T)/math.sqrt(scale))
                reg.append(nu/scale)
            for i in range(4):
                for j in range(4):
                    if g==0 or i//2<=j//2:
                        h=0
                        if g==1:
                            h=1+i//2
                            if i//2!=j//2:
                                h=3
                        C=U[i]@U[j].T
                        if i==j:
                            C+=reg[i]*(T[i]@T[i].T)
                        G[h]+=wt*_kron(A[i]@A[j].T,C)
    return G,L[0]@L[1].T

def _gram(x,z,par,G,V):
    i=((x[:,0]*4+x[:,2])*8+x[:,3])[:,None]
    j=(z[:,0]*4+z[:,2])*8+z[:,3]
    l=x[:,1,None]
    r=z[:,1]
    K=G[0][i,j]+G[1][i,j]*par[0][1][l,r]
    K+=G[2][i,j]*par[1][1][l,r]
    K+=G[3][i,j]*V[l,r]+G[3].T[i,j]*V.T[l,r]
    n=np.maximum(0.,par[0][3]-par[1][3]/8.)
    K+=((i//8==j//8)*(l==r))*n[x[:,0],None]
    if len(G)>4:
        K+=(i<96)*(j<96)*G[4][i%96,j%96]*G[5][l,r]
    return K

def _reverse(raw,Y,par,G,V):
    for A in G:
        A[:96,:]*=.42
        A[:,:96]*=.42
    mask=raw[:,0]<3
    x=raw[mask]
    y=Y[mask]
    p=x[:,0]
    Z=np.eye(3)[p]
    base=_gram(x,x,par,G,V)+np.diag(par[1][3][p])
    v=[1400.,88.,46.,62.,26.,25.,30.,62.]
    rho=[.3,.48,.42,.32,.4,.26,.34,.14]
    P0=[v[i]*(rho[i]+(1.-rho[i])*np.eye(3)) for i in range(8)]
    P=P0
    C0=[_norm(np.eye(k)) for k in (12,4,8)]
    C0[0]=.82*C0[0]+.18*par[0][1]
    C0[1]=.82*C0[1]+.18*par[0][2]
    C=C0
    X=[np.eye(len(C[j]))[x[:,j+1]] for j in range(3)]
    df=[1.,11.,3.,33.,7.,77.,21.,231.]
    for step in range(17):
        l,s,b=[C[j][x[:,j+1,None],x[None,:,j+1]] for j in range(3)]
        F=[1.,l,s,l*s,b,l*b,s*b,l*s*b]
        A=[D[p[:,None],p] for D in P]
        K=base.copy()
        for j in range(8):
            K+=A[j]*F[j]
        B=_inverse(K)
        a=B@y
        W=(a*np.array([.68,.32]))@a.T-B
        PN=[]
        for j in range(8):
            h=[5.,3.,2.,5.,3.,7.,5.,14.][j]
            R=Z.T@(W*F[j])@Z
            D=P[j]+.8*(P[j]@R@P[j]+h*(P0[j]-P[j]))/(df[j]+h)
            PN.append((D+D.T)*.5)
        CN=[]
        for j in range(3):
            bit=2**j
            R=sum(A[k]*F[k-bit] for k in range(8) if k//bit%2)
            R=X[j].T@(W*R)@X[j]
            h=[27.,38.,28.][j]
            D=(1152./len(C[j]))*C[j]+C[j]@R@C[j]+h*C0[j]
            CN.append(_norm(.25*C[j]+.75*_norm(D)))
        P=PN
        C=CN
    T=[np.ones((32,32)),_kron(C[1],np.ones((8,8))),
       _kron(np.ones((4,4)),C[2]),_kron(C[1],C[2])]
    G[0][:96,:96]+=sum(_kron(P[2*j],T[j]) for j in range(4))
    G.append(sum(_kron(P[2*j+1],T[j]) for j in range(4)))
    G.append(C[0])

def fit(X,y):
    x,rows=_menus(X)
    n=len(x)
    cols=X[:,3]
    seen=np.zeros((n,8))
    seen[rows,cols]=1.
    ii,jj=np.nonzero(seen==0.)
    Y=np.zeros((n,8,2))
    t=np.clip(y,0.,100.)
    z=22.*np.log((t+7.)/(114.-t))+9.
    z=z+22.*(y-t)*(1./(t+7.)+1./(114.-t))
    Y[rows,cols,0]=y-42.
    Y[rows,cols,1]=z
    mix=np.array([.34,.66])
    O=np.column_stack((np.arange(15)>=3,np.arange(15)<3))*1.
    U=O.T/np.array([12.,3.])[:,None]
    T=np.eye(15)-O@U
    C0=_priors(T)
    Hm=np.array([[[2500.,2200.],[2200.,2500.]],
                 [[128.,42.],[42.,88.]],[[40.,15.],[15.,50.]],
                 [[43.,13.],[13.,43.]]])
    Hd=np.array([[[16.,6.],[6.,16.]],[[13.,5.],[5.,13.]],
                 [[16.,6.],[6.,16.]],[[13.,4.],[4.,13.]]])
    priors=[(Hm,[350.,78.,52.,33.],9.),(Hd,[18.,10.,16.,9.],27.)]
    par=[_init(C0,v,O) for v in priors]
    shapes=[C0,C0]
    Z=[np.eye(len(C0[j]))[x[:,j]] for j in range(3)]
    for step in range(19):
        F=[_features(x,x,c) for c in par]
        A=_inverse(_kernel(F[0])+np.diag(par[0][3][x[:,0]]))
        B=_inverse(_kernel(F[1])+np.diag(par[1][3][x[:,0]]))
        if len(ii)>0:
            if step in (0,2,5,9,14,18):
                R0,R1=_missing(A,B,Y,ii,jj)
            Q=A-A@R0@A
            R=7.*B-B@R1@B
        else:
            Q=A
            R=7.*B
        a,d=_coeff(A,B,Y)
        if step<18:
            W=(a*mix)@a.T-Q
            V=(d*mix).reshape(n,16)@d.reshape(n,16).T-R
            pm,cm=_update(par[0],priors[0],C0,shapes[1],F[0],W,Z,1,O,U,T)
            pd,cd=_update(par[1],priors[1],C0,shapes[0],F[1],V,Z,7,O,U,T)
            par=[pm,pd]
            shapes=[cm,cd]
    G,V=_joint(par,x,a,d,mix)
    i,j=np.nonzero(seen)
    raw=np.column_stack((x[i],j))
    _reverse(raw,Y[i,j],par,G,V)
    N=len(raw)
    K=np.empty((N,N))
    for k in range(0,N,192):
        K[k:k+192]=_gram(raw[k:k+192],raw,par,G,V)
    r=np.arange(N)
    K[r,r]+=par[1][3][raw[:,0]]
    coef=la.cho_solve(la.cho_factor(K),Y[i,j])
    return ((par,G,V,coef),(Q,R),(raw,))

def _back(z):
    return 121./(1.+np.exp(np.clip((9.-z)/22.,-60.,60.)))-7.

def predict(state,X):
    learned,buffers,examples=state
    par,G,V,coef=learned
    Q,R=buffers
    raw=examples[0]
    x=np.unique(raw[:,:3],axis=0)
    q,rows=_menus(X)
    z=np.column_stack((q[rows],X[:,3]))
    val=np.empty((len(X),2))
    for i in range(0,len(X),192):
        val[i:i+192]=_gram(z[i:i+192],raw,par,G,V)@coef
    K=_kernel(_features(q,x,par[0]))
    L=_kernel(_features(q,x,par[1]))
    diag=[]
    for P,C,S,noise in par:
        p=[A[q[:,0],q[:,0]] for A in P]
        l=C[q[:,1],q[:,1]]
        s=S[q[:,2],q[:,2]]
        diag.append(_kernel((p,l,s))+noise[q[:,0]])
    var=diag[0]-((K@Q)*K).sum(axis=1)
    var+=(7.*diag[1]-((L@R)*L).sum(axis=1))/8.
    spread=np.sqrt(3.*np.maximum(var[rows],0.))
    t=val[:,1]
    back=(4.*_back(t)+_back(t+spread)+_back(t-spread))/6.
    w=np.where(z[:,0]<3,.72,.34)
    return np.clip(w*(val[:,0]+42.)+(1.-w)*back,0.,100.)
