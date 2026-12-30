def factors(X):
    u = X[:,0]
    a = np.where(u < 3, 4, u-3)
    b = np.where(u < 3, np.array([2,0,1,0,0,0,0])[u], np.minimum(2,X[:,1]))
    return (3*a+b, a, b, X[:,2], X[:,3], X[:,4])
def design(X,R,level):
    p,a,b,l,r,s = factors(X)
    Z = np.column_stack((5*np.ones(len(X)),3*np.eye(5)[a],3*np.eye(3)[b],2*np.eye(15)[p],
                         3*np.eye(12)[l],4*np.eye(4)[s],2*np.eye(48)[4*l+s],
                         2.3*np.eye(60)[4*p+s],2*np.eye(60)[12*a+l],2*np.eye(36)[12*b+l]))
    t = (level-50)/50
    trend = np.column_stack((5*np.ones(len(X)),3*np.eye(5)[a],3*np.eye(3)[b],3*np.eye(12)[l],4*np.eye(4)[s]))
    Z = np.column_stack((Z*(1.20-0.80*t*t)[:,None],trend*t[:,None]))
    B = (np.eye(8)[r] - 0.125) @ R
    return (Z[:,:,None]*B[:,None,:]).reshape(len(X),-1)
def menus(X):
    p,a,b,l,r,s = factors(X)
    return np.column_stack((p,l,s))
def profile(M):
    T = M.reshape(len(M),-1)
    T = T - T.mean(1,keepdims=True)
    T = T - T.mean(0,keepdims=True)
    C = T @ T.T
    C = C / max(1,np.mean(np.diag(C)))
    vals, vec = la.eigh(C)
    denoised = (vec*np.maximum(vals-0.23,0.0)) @ vec.T
    return denoised / max(0.1,np.mean(np.diag(denoised)))
def kernel(X, Z, C, D):
    p,l,s = [(u[:,None] == v[None,:]).astype(float) for u,v in zip(X.T,Z.T)]
    P = C[X[:,0,None],Z[None,:,0]]
    L = D[X[:,1,None],Z[None,:,1]]
    same = (X[:,0,None]//3 == Z[None,:,0]//3).astype(float)
    bromide = (X[:,0,None]//3 == 4).astype(float)
    shared = same*(0.24 + 0.76*bromide)*(50*l + 48*s + 64*l*s + 28*L*s)
    return (900 + 300*p + 144*l + 49*s + 125*P*L + 75*P*s + 60*L*s + 65*P*L*s + shared)
def fit(X, y):
    M = menus(X)
    groups = M @ np.array([48,4,1])
    G = np.array(list(itertools.product(range(15),range(12),range(4))))
    n = np.bincount(groups,minlength=720)
    idx = n>0
    A = G[idx]
    H = (np.arange(720)[:,None] == groups[None,:]).astype(float)
    av = H / np.maximum(n[:,None],1)
    res = y-(av@y)[groups]
    V = H @ (np.eye(8)[X[:,3]] * res[:,None])
    R = V.T @ V
    R = la.cholesky(0.3*np.eye(8) + 0.7*R/np.mean(np.diag(R)),lower=True)
    B = design(X,R,(av@y)[groups])
    Bc = B - (av @ B)[groups]
    w = la.solve(Bc.T@Bc+75*np.eye(B.shape[1]), Bc.T@(y-(av@y)[groups]),assume_a='pos')
    z = (av @ (y-B@w))[idx]
    z = (z-50)/50
    z = 50*z/(1.0-0.49*z*z)**0.5
    q = np.arange(15)
    prior = ((q[:,None]//3 == q[None,:]//3)*0.5 + (q[:,None]%3 == q[None,:]%3)*0.5)
    C = 0.5*prior + 0.5*np.eye(15)
    D = np.eye(12)
    for step in range(10):
        K = kernel(G,A,C,D)
        alpha = la.solve(K[idx] + np.diag(25 + 75/n[idx]),z,assume_a='pos')
        if step < 9:
            f = K @ alpha
            f[idx] = z
            tensor = f.reshape(15,12,4)
            C = 0.82*profile(tensor)+0.13*prior+0.05*np.eye(15)
            D = 0.92*profile(tensor.transpose(1,0,2))+0.08*np.eye(12)
    return (w,alpha,C,D,R), (), (A,)
def predict(state, X):
    learned, buffers, examples = state
    w,alpha,C,D,R = learned
    f = kernel(menus(X),examples[0],C,D)@alpha
    level = 50 + f/(1.0 + 0.49*(f/50)**2)**0.5
    return design(X,R,level)@w + level
