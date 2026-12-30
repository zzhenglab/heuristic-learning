def _menus(X):
    q = X[:, 0]
    r = X[:, 1]
    p = np.where(q < 3, q, 3 * (q - 2) + r - (r > 2))
    u, ix = np.unique((p * 12 + X[:, 2]) * 4 + X[:, 4], return_inverse=True)
    return np.column_stack((u // 48, (u // 4) % 12, u % 4)), ix

def _norm(C):
    C = (C + C.T) * 0.5
    C = C - C.mean(axis=0)
    C = C - C.mean(axis=1)[:, None]
    return C * (len(C) / max(1.e-12, np.trace(C)))

def _same(a):
    a = np.array(a)
    return (a[:, None] == a[None, :]) * 1.0

def _priors():
    q = [0, 1, 2] + [i for i in range(3, 7) for j in range(3)]
    r = [2, 2, 2] + [0, 1, 3] * 4
    b = [0, 1, 2] + [1, 2, 0] * 4
    e = [3, 3, 3] + q[3:]
    P = (0.19 * np.eye(15) + 0.39 * _same(q) + 0.28 * _same(r)
         + 0.09 * _same(b) + 0.05 * _same(e))
    L = (0.64 * np.eye(12)
         + 0.19 * _same([0, 0, 1, 2, 3, 3, 0, 4, 4, 5, 5, 5])
         + 0.10 * _same([0, 0, 1, 2, 3, 3, 0, 2, 2, 3, 3, 0])
         + 0.07 * _same([0, 1, 2, 1, 3, 3, 1, 0, 0, 4, 4, 4]))
    S = 0.88 * np.eye(4) + 0.12 * _same([0, 0, 1, 2])
    return [_norm(P), _norm(L), _norm(S)]

def _features(x, z, C):
    return [C[j][x[:, j, None], z[None, :, j]] for j in range(3)]

def _kernel(F, v):
    p, l, s = F
    return (v[0] + v[1] * p + l * (v[2] + v[3] * p)
            + s * (v[4] + v[5] * p + l * (v[6] + v[7] * p)))

def _inverse(K):
    return la.cho_solve(la.cho_factor(K), np.eye(len(K)))

def _coeff(A, B, Y):
    m = Y.mean(axis=1)
    d = (Y - m[:, None, :]).reshape(len(Y), 16)
    return A @ m, (B @ d).reshape(len(Y), 8, 2)

def _missing(A, B, Y, ii, jj):
    n = len(Y)
    H = (jj[:, None] == jj[None, :]) * 1.0 - 0.125
    R = _inverse(A[ii[:, None], ii] / 64.0 + H * B[ii[:, None], ii])
    a, d = _coeff(A, B, Y)
    Y[ii, jj] -= R @ (a[ii] / 8.0 + d[ii, jj])
    loc = (ii[:, None] * n + ii[None, :]).ravel()
    U = np.bincount(loc, weights=R.ravel(), minlength=n*n).reshape(n, n)
    V = np.bincount(loc, weights=(R * H).ravel(), minlength=n*n).reshape(n, n)
    return U / 64.0, V

def _update(v, v0, C, C0, other, F, W, Z, m):
    p, l, s = F
    n = len(p)
    pl = p * l
    terms = [1.0, p, l, pl, s, p*s, l*s, pl*s]
    score = np.array([(W * t).sum() for t in terms] + [np.trace(W)])
    df = np.array([1., 14., 11., 154., 3., 42., 33., 462., n]) * m
    nu = np.array([3., 2.5, 2.5, 9., 1.5, 5., 5., 25., 50.])
    if m > 1:
        nu = nu * 2.4
    v1 = v + 0.72 * (v*v*score + nu*(v0-v)) / (df+nu)
    v1 = np.maximum(v1, 0.02)
    if m == 1:
        v1[0] = v0[0]
    C1 = []
    for j in range(3):
        if j == 0:
            t = v[1] + v[3]*l + s*(v[5]+v[7]*l)
        if j == 1:
            t = v[2] + v[3]*p + s*(v[6]+v[7]*p)
        if j == 2:
            t = v[4] + v[5]*p + l*(v[6]+v[7]*p)
        R = Z[j].T @ (W*t) @ Z[j]
        k = 720.0 / len(C[j])
        a = [9., 10., 9.][j]
        b = [5., 5., 7.][j]
        if m > 1:
            a = a * 0.62
            b = b * 0.85
        E = k*C[j] + (C[j] @ R @ C[j])/m
        P = _norm(E + a*C0[j] + b*other[j])
        C1.append(_norm(0.18*C[j] + 0.82*P))
    return v1, C1

def _base_coeff(A, G, noise, Y, d, ii, jj, mix):
    n = len(Y)
    H = np.eye(8) - 0.125
    D = np.zeros((8, 8))
    for j in range(2):
        D += mix[j] * (d[:, :, j].T @ G @ d[:, :, j])
    D = H @ D @ H
    D = D + (0.035*np.trace(D) + 1.e-7)*H
    D = 7.0*D/np.trace(D)
    lam, U = la.eigh((D+D.T)*0.5)
    invs = []
    T = A[ii[:, None], ii]/64.0
    rhs = (A @ Y.mean(axis=1))[ii]/8.0
    for k in range(1, 8):
        u = U[:, k]
        B = _inverse(lam[k]*G + noise*np.eye(n))
        invs.append(B)
        if len(ii) > 0:
            a = u[jj]
            T += B[ii[:, None], ii] * a[:, None] * a[None, :]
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
    z = 22.*np.log((t+7.)/(114.-t)) + 9.
    z = z + 22.*(y-t)*(1./(t+7.)+1./(114.-t))
    Y[rows, cols, 0] = y-42.
    Y[rows, cols, 1] = z
    mix = np.array([0.34, 0.66])
    C0 = _priors()
    C = [C0, C0]
    v0 = [np.array([2500., 350., 112., 90., 31., 59., 40., 35., 5.]),
          np.array([12., 19., 12., 10., 14., 16., 13., 9., 27.])]
    v = [v0[0].copy(), v0[1].copy()]
    Z = [np.eye(len(C0[j]))[x[:, j]] for j in range(3)]
    I = np.eye(n)
    for step in range(20):
        F = [_features(x, x, c) for c in C]
        M = _kernel(F[0], v[0])
        G = _kernel(F[1], v[1])
        A = _inverse(M + v[0][8]*I)
        B = _inverse(G + v[1][8]*I)
        if len(ii) > 0:
            if step in (0, 2, 5, 9, 14, 19):
                U, V = _missing(A, B, Y, ii, jj)
            Q = A - A @ U @ A
            R = 7.*B - B @ V @ B
        else:
            Q = A
            R = 7.*B
        a, d = _coeff(A, B, Y)
        if step < 19:
            W = (a*mix) @ a.T - Q
            H = (d*mix).reshape(n, 16) @ d.reshape(n, 16).T - R
            vm, cm = _update(v[0], v0[0], C[0], C0, C[1], F[0], W, Z, 1)
            vd, cd = _update(v[1], v0[1], C[1], C0, C[0], F[1], H, Z, 7)
            C = [cm, cd]
            v = [vm, vd]
    a, d = _base_coeff(A, G, v[1][8], Y, d, ii, jj, mix)
    return ((C, v, a, d), (Q, R), (x,))

def _back(z):
    return 121./(1.+np.exp(np.clip((9.-z)/22., -60., 60.)))-7.

def predict(state, X):
    learned, buffers, examples = state
    C, v, a, d = learned
    Q, R = buffers
    x = examples[0]
    q, rows = _menus(X)
    m = len(q)
    K = _kernel(_features(q, x, C[0]), v[0])
    L = _kernel(_features(q, x, C[1]), v[1])
    val = (K @ a)[:, None, :] + (L @ d).reshape(m, 8, 2)
    diag = []
    for k in range(2):
        f = [C[k][j][q[:, j], q[:, j]] for j in range(3)]
        diag.append(_kernel(f, v[k]) + v[k][8])
    var = diag[0] - ((K @ Q)*K).sum(axis=1)
    var += (7.*diag[1] - ((L @ R)*L).sum(axis=1))/8.
    spread = np.sqrt(3.*np.maximum(var, 0.))[:, None]
    z = val[:, :, 1]
    back = (4.*_back(z) + _back(z+spread) + _back(z-spread))/6.
    pred = 0.34*(val[:, :, 0]+42.) + 0.66*back
    return np.clip(pred[rows, X[:, 3]], 0., 100.)
