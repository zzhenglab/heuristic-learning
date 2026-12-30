def profiles(X, y, i, j, m, n):
    count = np.zeros((m,n))
    total = np.zeros((m,n))
    np.add.at(count, (i,j), 1.0)
    np.add.at(total, (i,j), y-y.mean())
    c = count.reshape(m,n//4,4)
    v = total.reshape(m,n//4,4)
    b = np.zeros((1,n//4,4))
    for k in range(8):
        a = np.sum(v-c*b,axis=1,keepdims=True)/(np.sum(c,axis=1,keepdims=True)+0.3)
        b = np.sum(v-c*a,axis=0,keepdims=True)/(np.sum(c,axis=0,keepdims=True)+0.3)
    a = 0.70*a + 0.30*a.mean(axis=2,keepdims=True)
    D = (total-count*(a+0.90*b).reshape(m,n))/np.maximum(count,1.0)
    R = D.copy()
    I = np.eye(m)
    keep = np.sum(count,axis=0)>0
    R = R[:,keep].copy()
    D = D[:,keep].copy()
    count = count[:,keep].copy()
    n = D.shape[1]
    for step in range(7):
        C = R @ R.T / n
        H = (I + C/30.0)[None,:,:] * np.ones((n,1,1))
        H[:,np.arange(m),np.arange(m)] += 1.0/np.maximum(count.T,0.000001)
        R = C @ np.linalg.solve(H,D.T).T / 30.0
        R = (count*D + 2.0*R)/(count+2.0)
    G = R @ R.T / n
    z = (np.diag(G)+12.0)**0.30 * 125.0**0.20
    return G/z[:,None]/z[None,:]

def solvent_cov(X,y,p):
    i = X[:,4]
    j = X[:,2]
    C = np.zeros((4,28,12))
    V = np.zeros((4,28,12))
    np.add.at(C,(i,p,j),1.0)
    np.add.at(V,(i,p,j),y-y.mean())
    b = np.zeros((4,1,12))
    for k in range(7):
        a = np.sum(V-C*b,axis=2,keepdims=True)/(np.sum(C,axis=2,keepdims=True)+0.4)
        b = np.sum(V-C*a,axis=1,keepdims=True)/(np.sum(C,axis=1,keepdims=True)+0.4)
    R = (V-C*(a+b))/(C+1.0)
    W = C/(C+1.0)
    R -= W*R.sum(0)/np.maximum(0.5,W.sum(0))
    M = R.reshape(4,336)
    G = M @ M.T
    G = G / (0.01+np.diag(G).mean())
    return 0.46*np.eye(4)+0.42*G+0.14

def kernel(A, B, mats):
    q, b, l, d, s = [(A[:, i, None] == B[None, :, i]).astype(float) for i in range(5)]
    s = mats[2][A[:,4,None],B[None,:,4]]
    ia = 4*A[:,0]+A[:,1]
    ib = 4*B[:,0]+B[:,1]
    P = mats[0][ia[:,None],ib[None,:]]
    ra = (A[:,0,None] < 3).astype(float)
    rb = (B[None,:,0] < 3).astype(float)
    both = ra*rb
    P *= (1.0-0.25*ra)*(1.0-0.25*rb)
    bromide = (A[:,0,None] <= 3).astype(float)*(B[None,:,0] <= 3).astype(float)
    L = mats[1][A[:,2,None],B[None,:,2]]
    boron = np.array([3,0,1,0,0,0,0])
    u = np.where(A[:,0]<3,boron[A[:,0]],A[:,1])
    v = np.where(B[:,0]<3,boron[B[:,0]],B[:,1])
    t = (u[:,None] == v[None,:]).astype(float)
    h = 120*q + 110*b + 30*q*b + 90*l + 9*d + 32*s
    h += (14*q+9*b+7*q*b+5*t+76*P)*(l+0.95*L)
    h += (12*q+11*b+7*q*b+7*t+27*P)*s + (l+0.5*L)*(31*s+8*d)
    h += d*(3*q+4*b+9*s+2*q*b+4*t+12*P)
    h += (l+1.24*L)*s*(5*q + 5*b + 4*d + 29*P)
    h += d*(l*(3*q + 3*b+4*P) + s*(3*q + 3*b+5*t))
    h += both*(28*l + 18*s + 6*d + 37*l*s + 6*l*d + 4*s*d)
    h += bromide*(8*l+6*s+6*l*s)
    return h

def fit(X, y):
    t = np.clip((y-50.0)/50.0,-1.1,1.1)
    y = np.where(X[:,0]<3, y, 50.0 + 44.0*t/np.sqrt(1.0-0.42*t*t))
    p = 4*X[:,0]+X[:,1]
    mats = (profiles(X,y,p,X[:,2]*4+X[:,4],28,48),profiles(X,y,X[:,2],p*4+X[:,4],12,112),solvent_cov(X,y,p))
    n = len(X)
    K = np.empty((n, n))
    for a in range(0, n, 256):
        K[a:a+256] = kernel(X[a:a+256], X, mats)
    K[np.arange(n), np.arange(n)] += 95.0
    mu = float(y.mean())
    w = la.cho_solve(la.cho_factor(K, overwrite_a=True), y-mu)
    return (mu, w, mats), (), (X.copy(),)

def predict(state, X):
    (mu, w, mats), buf, (Z,) = state
    out = np.empty(len(X))
    for a in range(0, len(X), 256):
        out[a:a+256] = mu + kernel(X[a:a+256], Z, mats) @ w
    z = (out-50.0)/44.0
    return np.where(X[:,0]<3, out, 50.0 + 48.75*z/np.sqrt(1.0+0.42*z*z))
