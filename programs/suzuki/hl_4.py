def factors(X):
    q, b, c, d, e = X.T
    i = np.where(q < 3, q, 3*(q-2) + np.where(b == 3, 2, b))
    return np.stack([q,b,i,c,e],axis=1)

def profile(i, j, n, m, y):
    ij = i*m + j
    cnt = np.bincount(ij, minlength=n*m).reshape(n,m)
    val = np.bincount(ij, weights=y, minlength=n*m).reshape(n,m)
    H = val / np.maximum(cnt, 1)
    mask = (cnt > 0).astype(float)
    for z in range(4):
        H = H - mask * (H.sum(axis=1) / np.maximum(mask.sum(axis=1),1))[:,None]
        H = H - mask * (H.sum(axis=0) / np.maximum(mask.sum(axis=0),1))[None,:]
    F = H
    for step in range(10):
        u,s,v = la.svd(F,full_matrices=False)
        smooth = (u * np.maximum(0, s - 34)) @ v
        F = H + (1-mask)*smooth
    A = F @ F.T
    return A / (A.diagonal().mean() + 0.01)

def affinity(i, j, n, deviations, mask):
    H = np.zeros((n,4,8))
    for r in range(n):
        for s in range(4):
            group = (i == r) & (j == s)
            H[r,s] = deviations[group].sum(axis=0)/(mask[group].sum(axis=0)+1)
    H = H - H.mean(axis=0)
    F = H.reshape(n,32)
    A = F @ F.T
    return A/(A.diagonal().mean()+0.01)

def kernel(X, Z, P, C, U, W, S):
    a, b, h, c, e = [(X[:, t, None] == Z[None, :, t]).astype(float) for t in range(5)]
    p = P[X[:,2,None],Z[None,:,2]]
    g = C[X[:,3,None],Z[None,:,3]]
    s = S[X[:,4,None],Z[None,:,4]]
    e = 0.55*e + 0.45*s
    main = (2000 + 300*a + 200*b + 175*c + 80*e + 85*h
            + (32*a + 12*b + 6*h + 75*p)*(c + 0.8*g)
            + (28*a + 15*b + 8*h + 60*p)*e + (27*c + 48*g)*e
            + (14*a + 6*b + 30*p)*(c + 0.7*g)*e)
    base = (25 + 5*a + 4*b + 2*h + 7*c + 16*e + 7*p + 7*g
            + 4*(a + b + c + p + g)*e + 3*(a + b + p)*(c + 0.6*g))
    u = U[X[:,2,None],Z[None,:,2]]
    v = W[X[:,3,None],Z[None,:,3]]
    base = base + (7*u + 7*v)*(1 + 2*e) + 5*(u*c + v*a) + 4*u*v
    return main, base

def fit(X, y):
    delta = np.clip(y-50,-65,65)
    y = 50 + delta/(1 - np.abs(delta)/190)
    Z, idx = np.unique(factors(X), axis=0, return_inverse=True)
    q,b,i,j,l = Z.T
    d = X[:,3]
    n = len(Z)
    cnt = np.bincount(idx)
    Y = np.zeros((n,8))
    Y[idx,d] = y
    mask = np.zeros((n,8))
    mask[idx,d] = 1
    avg = Y.sum(axis=1) / cnt
    P = profile(i, 4*j+l, 15, 48, avg)
    C = profile(j, 4*i+l, 12, 60, avg)
    deviations = Y - avg[:,None]*mask
    U = affinity(i, l, 15, deviations, mask)
    W = affinity(j, l, 12, deviations, mask)
    S = profile(l, 12*i+j, 4, 180, avg)
    P = 0.85*P + 0.15*U
    C = 0.85*C + 0.15*W
    M, B = kernel(Z, Z, P, C, U, W, S)
    R = la.cho_factor(M + np.diag(88 / cnt))
    T = [la.cho_factor(B + np.diag(88 + 1e7*(1 - mask[:,r]))) for r in range(8)]
    delta = np.zeros_like(Y)
    for z in range(7):
        w = la.cho_solve(R, avg - (delta*mask).sum(axis=1)/cnt)
        mu = M @ w
        V = np.stack([la.cho_solve(T[r], mask[:,r] * (Y[:,r]-mu)) for r in range(8)], axis=1)
        V = V - V.mean(axis=1)[:,None]
        delta = B @ V
    return (w, V, P, C, U, W, S), (), (Z,)

def predict(state, X):
    learned, buffers, examples = state
    w, V, P, C, U, W, S = learned
    M, B = kernel(factors(X), examples[0], P, C, U, W, S)
    z = M @ w + (B @ V)[np.arange(len(X)), X[:,3]] - 50
    return 50 + 0.978*z/(1 + np.abs(z)/190)
