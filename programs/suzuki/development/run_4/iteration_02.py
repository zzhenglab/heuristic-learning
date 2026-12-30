def _menus(X):
    q = X[:, 0]
    r = X[:, 1]
    p = np.where(q < 3, q, 3*(q-2)+r-(r > 2))
    u, ix = np.unique((p*12+X[:, 2])*4+X[:, 4], return_inverse=True)
    return np.column_stack((u//48, (u//4)%12, u%4)), ix

def _norm(C):
    C = (C+C.T)*0.5
    C = C-C.mean(axis=0)
    C = C-C.mean(axis=1)[:, None]
    return C*(len(C)/max(1.e-12, np.trace(C)))

def _same(a):
    a = np.array(a)
    return (a[:, None] == a[None, :])*1.

def _priors(T):
    q = [0, 1, 2]+[i for i in range(3, 7) for j in range(3)]
    r = [2, 2, 2]+[0, 1, 3]*4
    b = [0, 1, 2]+[1, 2, 0]*4
    P = (0.19*np.eye(15)+0.41*_same(q)+0.23*_same(r)
         +0.09*_same(b)+0.08*_same([i == 0 for i in b]))
    a = np.array([0.83]*3+[1.]*12)
    P = T @ (P*a[:, None]*a[None, :]) @ T
    L = (0.64*np.eye(12)
         +0.19*_same([0, 0, 1, 2, 3, 3, 0, 4, 4, 5, 5, 5])
         +0.10*_same([0, 0, 1, 2, 3, 3, 0, 2, 2, 3, 3, 0])
         +0.07*_same([0, 1, 2, 1, 3, 3, 1, 0, 0, 4, 4, 4]))
    S = 0.88*np.eye(4)+0.12*_same([0, 0, 1, 2])
    return [_norm(P), _norm(L), _norm(S)]

def _init(C, prior, O):
    H, v, noise = prior
    P = [O @ H[j] @ O.T+v[j]*C[0] for j in range(4)]
    return (P, C[1], C[2], np.ones(15)*noise)

def _features(x, z, par):
    P, L, S, noise = par
    p = [A[x[:, 0, None], z[None, :, 0]] for A in P]
    l = L[x[:, 1, None], z[None, :, 1]]
    s = S[x[:, 2, None], z[None, :, 2]]
    return p, l, s

def _kernel(F):
    p, l, s = F
    return p[0]+p[1]*l+s*(p[2]+p[3]*l)

def _inverse(K):
    return la.cho_solve(la.cho_factor(K), np.eye(len(K)))

def _coeff(A, B, Y):
    m = Y.mean(axis=1)
    d = (Y-m[:, None, :]).reshape(len(Y), 16)
    return A @ m, (B @ d).reshape(len(Y), 8, 2)

def _missing(A, B, Y, ii, jj):
    n = len(Y)
    H = (jj[:, None] == jj[None, :])*1.-0.125
    R = _inverse(A[ii[:, None], ii]/64.+H*B[ii[:, None], ii])
    a, d = _coeff(A, B, Y)
    Y[ii, jj] -= R @ (a[ii]/8.+d[ii, jj])
    loc = (ii[:, None]*n+ii[None, :]).ravel()
    U = np.bincount(loc, weights=R.ravel(), minlength=n*n).reshape(n, n)
    V = np.bincount(loc, weights=(R*H).ravel(), minlength=n*n).reshape(n, n)
    return U/64., V

def _update(par, prior, C0, other, F, W, Z, m, O, U, T):
    P, L, S, noise = par
    p, l, s = F
    H0, v0, n0 = prior
    fs = [1., l, s, l*s]
    df = [1., 11., 3., 33.]
    eff = 1.
    if m > 1:
        eff = 2.5
    E = []
    vv = []
    pool = (9.*C0[0]+5.*other[0])/eff**0.4
    for j in range(4):
        R = Z[0].T @ (W*fs[j]) @ Z[0]
        A = P[j]+(P[j] @ R @ P[j])/(m*df[j])
        A = (A+A.T)*0.5
        E.append(A)
        D = T @ A @ T
        v = max(1.e-5, np.trace(D)/15.)
        vv.append(v)
        pool = pool+df[j]*D/v
    C = _norm(pool)
    P1 = []
    for j in range(4):
        k = eff*df[j]
        h = [3., 2.5, 2., 4.][j]
        H = (k*(U @ E[j] @ U.T)+h*H0[j])/(k+h)
        v = (k*vv[j]+1.2*v0[j])/(k+1.2)
        w = k/(k+21.)
        if j == 0 and m == 1:
            H = H0[j]
            w = 0.
        target = O @ H @ O.T+v*C
        A = (1.-w)*target+w*E[j]
        P1.append(0.16*P[j]+0.84*A)
    shapes = [C]
    for j in range(1, 3):
        if j == 1:
            A = L
            f = p[1]+s*p[3]
            k = 60.
        if j == 2:
            A = S
            f = p[2]+l*p[3]
            k = 180.
        R = Z[j].T @ (W*f) @ Z[j]
        D = k*A+(A @ R @ A)/m
        D = D+(10.*C0[j]+6.*other[j])/eff**0.4
        shapes.append(_norm(0.18*A+0.82*_norm(D)))
    r = 11./eff**0.4
    target = 0.48*n0+0.52*noise.mean()
    delta = noise*noise*(Z[0].T @ np.diag(W))/m
    n1 = noise+0.75*(delta+r*(target-noise))/(Z[0].sum(axis=0)+r)
    return (P1, shapes[1], shapes[2], np.maximum(n1, 0.05)), shapes

def _base_coeff(A, G, noise, Y, d, ii, jj, mix):
    n = len(Y)
    H = np.eye(8)-0.125
    D = np.zeros((8, 8))
    for j in range(2):
        D += mix[j]*(d[:, :, j].T @ G @ d[:, :, j])
    D = H @ D @ H
    D = D+(0.035*np.trace(D)+1.e-7)*H
    D = 7.*D/np.trace(D)
    lam, U = la.eigh((D+D.T)*0.5)
    invs = []
    T = A[ii[:, None], ii]/64.
    rhs = (A @ Y.mean(axis=1))[ii]/8.
    for k in range(1, 8):
        u = U[:, k]
        B = _inverse(lam[k]*G+noise)
        invs.append(B)
        if len(ii) > 0:
            a = u[jj]
            T += B[ii[:, None], ii]*a[:, None]*a[None, :]
            f = B @ (Y*u[None, :, None]).sum(axis=1)
            rhs += a[:, None]*f[ii]
    if len(ii) > 0:
        Y[ii, jj] -= la.cho_solve(la.cho_factor(T), rhs)
    d1 = np.zeros_like(Y)
    for k in range(1, 8):
        u = U[:, k]
        f = invs[k-1] @ (Y*u[None, :, None]).sum(axis=1)
        d1 += lam[k]*f[:, None, :]*u[None, :, None]
    return A @ Y.mean(axis=1), d1.reshape(n, 16)

def fit(X, y):
    x, rows = _menus(X)
    n = len(x)
    cols = X[:, 3]
    seen = np.zeros((n, 8))
    seen[rows, cols] = 1.
    ii, jj = np.nonzero(seen == 0.)
    Y = np.zeros((n, 8, 2))
    t = np.clip(y, 0., 100.)
    z = 22.*np.log((t+7.)/(114.-t))+9.
    z = z+22.*(y-t)*(1./(t+7.)+1./(114.-t))
    Y[rows, cols, 0] = y-42.
    Y[rows, cols, 1] = z
    mix = np.array([0.34, 0.66])
    O = np.column_stack((np.arange(15) >= 3, np.arange(15) < 3))*1.
    U = O.T/np.array([12., 3.])[:, None]
    T = np.eye(15)-O @ U
    C0 = _priors(T)
    Hm = np.array([[[2500., 2200.], [2200., 2500.]],
                   [[128., 42.], [42., 88.]],
                   [[40., 15.], [15., 50.]],
                   [[43., 13.], [13., 43.]]])
    Hd = np.array([[[16., 6.], [6., 16.]],
                   [[13., 5.], [5., 13.]],
                   [[16., 6.], [6., 16.]],
                   [[13., 4.], [4., 13.]]])
    priors = [(Hm, np.array([350., 78., 52., 33.]), 7.),
              (Hd, np.array([18., 10., 16., 9.]), 27.)]
    par = [_init(C0, v, O) for v in priors]
    shapes = [C0, C0]
    Z = [np.eye(len(C0[j]))[x[:, j]] for j in range(3)]
    for step in range(20):
        F = [_features(x, x, c) for c in par]
        M = _kernel(F[0])
        G = _kernel(F[1])
        A = _inverse(M+np.diag(par[0][3][x[:, 0]]))
        N = np.diag(par[1][3][x[:, 0]])
        B = _inverse(G+N)
        if len(ii) > 0:
            if step in (0, 2, 5, 9, 14, 19):
                R0, R1 = _missing(A, B, Y, ii, jj)
            Q = A-A @ R0 @ A
            R = 7.*B-B @ R1 @ B
        else:
            Q = A
            R = 7.*B
        a, d = _coeff(A, B, Y)
        if step < 19:
            W = (a*mix) @ a.T-Q
            V = (d*mix).reshape(n, 16) @ d.reshape(n, 16).T-R
            pm, cm = _update(par[0], priors[0], C0, shapes[1], F[0],
                             W, Z, 1, O, U, T)
            pd, cd = _update(par[1], priors[1], C0, shapes[0], F[1],
                             V, Z, 7, O, U, T)
            par = [pm, pd]
            shapes = [cm, cd]
    a, d = _base_coeff(A, G, N, Y, d, ii, jj, mix)
    return ((par, a, d), (Q, R), (x,))

def _back(z):
    return 121./(1.+np.exp(np.clip((9.-z)/22., -60., 60.)))-7.

def predict(state, X):
    learned, buffers, examples = state
    par, a, d = learned
    Q, R = buffers
    x = examples[0]
    q, rows = _menus(X)
    m = len(q)
    K = _kernel(_features(q, x, par[0]))
    L = _kernel(_features(q, x, par[1]))
    val = (K @ a)[:, None, :]+(L @ d).reshape(m, 8, 2)
    diag = []
    for k in range(2):
        P, C, S, noise = par[k]
        p = [A[q[:, 0], q[:, 0]] for A in P]
        l = C[q[:, 1], q[:, 1]]
        s = S[q[:, 2], q[:, 2]]
        diag.append(_kernel((p, l, s))+noise[q[:, 0]])
    var = diag[0]-((K @ Q)*K).sum(axis=1)
    var += (7.*diag[1]-((L @ R)*L).sum(axis=1))/8.
    spread = np.sqrt(3.*np.maximum(var, 0.))[:, None]
    z = val[:, :, 1]
    back = (4.*_back(z)+_back(z+spread)+_back(z-spread))/6.
    pred = 0.34*(val[:, :, 0]+42.)+0.66*back
    return np.clip(pred[rows, X[:, 3]], 0., 100.)
