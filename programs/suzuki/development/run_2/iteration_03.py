def _encode(X):
    a, b, l, k, s = X.T
    p = np.where(a < 3, a, 3*a - 6 + np.minimum(b, 2))
    return np.column_stack((p, l, s, k))

def _same(x):
    x = np.array(x)
    return 1.*(x[:, None] == x[None, :])

def _priors():
    q = _same([0]*3 + [3]*3 + [4]*3 + [5]*3 + [6]*3)
    b = _same([2]*3 + [0, 1, 3]*4)
    f = _same([2, 0, 1] + [0, 1, 2]*4)
    r = _same([0]*3 + [1]*12)
    v = _same([1, 0, 0] + [0, 0, 1]*4)
    l = _same([0, 1, 2, 1, 3, 3, 0, 4, 4, 5, 6, 6])
    k = _same([0, 1, 2, 3, 3, 2, 3, 4])
    a = [.15 + .20*q + .14*b + .11*f + .09*r + .08*v + .23*np.eye(15),
         .49 + .10*l + .41*np.eye(12),
         .67 + .33*np.eye(4),
         .947 + .010*k + np.diag([.038,.047,.035,.044,.051,.030,.042,.067])]
    c = [.12 + .18*q + .15*b + .09*f + .07*v + .39*np.eye(15),
         .30 + .10*l + .60*np.eye(12),
         .35 + .65*np.eye(4),
         .12 + .10*k + np.diag([.68,.79,.75,.82,.85,.70,.73,.92])]
    return a, c

def _moment(M, H, n, prior, strength):
    E = M + (M @ H @ M)/n
    E = (E + E.T)*.5
    scale = max(1.e-9, np.trace(E)/len(M))
    return (n*E/scale + strength*prior)/(n+strength), scale

def _update(K, prior, pieces, bins, T, D, amp, extra, strength):
    count = 5760.
    full = amp*pieces[0]*pieces[1]*pieces[2]
    ratio = max(.05, 1. + np.sum(T*full)/count)
    factor = ratio
    new = []
    for j in range(3):
        m = len(K[j])
        W = amp*T*pieces[(j+1)%3]*pieces[(j+2)%3]
        H = np.bincount(bins[j], weights=W.ravel(),
                        minlength=m*m).reshape(m, m)
        P, s = _moment(K[j], H, count/m, prior[j], strength[j])
        new.append(P)
        factor *= s/ratio
    n = 720. + extra
    rb = max(.05, 1. + np.sum(D*K[3])/(8*n))
    P, s = _moment(K[3], D, n, prior[3], strength[3])
    new.append(P)
    adjust = s/rb
    factor *= adjust
    return new, amp*min(2.5, max(.4, factor)), adjust

def _complete(U, V, W, ii, jj, loc, grid, coef):
    C = []
    Z = V[jj]
    precision = np.zeros((len(ii), len(ii)))
    for j in range(8):
        c = (U*W[:, j]) @ U.T
        C.append(c)
        part = c.ravel()[loc]
        part *= Z[:, j, None]
        part *= Z[None, :, j]
        precision += part
    inv = la.inv(precision, check_finite=False)
    inv = (inv + inv.T)*.5
    grid[ii, jj] -= inv @ coef[ii, jj]
    coef = U @ ((U.T @ grid @ V)*W) @ V.T
    return coef, C, inv

def _uncertainty(C, inv, Z, loc, V, e, P, R, T, S, D, F):
    m = len(P)
    z = np.zeros((8, 8))
    diag1 = np.zeros(8)
    diag2 = np.zeros(8)
    for j in range(8):
        v = Z[:, j]
        weight = inv*v[:, None]
        weight *= v[None, :]
        M = np.bincount(loc.ravel(), weights=weight.ravel(),
                        minlength=m*m).reshape(m, m)
        c = C[j]
        Q = (c @ M) @ c
        T += e[j]*Q
        S += Q
        diag1[j] = np.sum(Q*P)
        diag2[j] = np.sum(Q*R)
        z[j] = ((inv*c.ravel()[loc]) @ v) @ Z
    diff = e[None, :] - e[:, None]
    safe = np.where(np.abs(diff) > 1.e-10, diff, 1.)
    d = (z-z.T)/safe
    f = z - e[None, :]*d
    ids = np.arange(8)
    d[ids, ids] = diag1
    f[ids, ids] = diag2
    D += V @ ((d+d.T)*.5) @ V.T
    F += V @ ((f+f.T)*.5) @ V.T

def _joint(groups, rows, base, response):
    m = len(groups)
    grid = np.zeros((m, 8))
    grid[rows, base] = response
    seen = np.zeros((m, 8))
    seen[rows, base] = 1.
    ii, jj = np.where(seen == 0)
    loc = ii[:, None]*m + ii[None, :]
    if len(ii):
        means = grid.sum(axis=1)/seen.sum(axis=1)
        diff = (grid-means[:, None])*seen
        offsets = diff.sum(axis=0)/np.maximum(1., seen.sum(axis=0))
        grid[ii, jj] = means[ii] + offsets[jj]
    A, C = _priors()
    G = list(A)
    H = list(C)
    ag, ah = 1., .065
    noise = np.ones(m)*.024
    ix = [groups[:, j] for j in range(3)]
    bins = [(v[:, None]*len(G[j])+v[None, :]).ravel()
            for j, v in enumerate(ix)]
    for step in range(25):
        g = [G[j][v[:, None], v[None, :]] for j, v in enumerate(ix)]
        h = [H[j][v[:, None], v[None, :]] for j, v in enumerate(ix)]
        P = ag*g[0]*g[1]*g[2]
        R = ah*h[0]*h[1]*h[2] + np.diag(noise)
        B = G[3]
        E = H[3]
        d, U = la.eigh(P, R, check_finite=False)
        e, V = la.eigh(B, E, check_finite=False)
        d = np.maximum(0., d)
        e = np.maximum(0., e)
        W = 1./(1. + d[:, None]*e[None, :])
        coef = U @ ((U.T @ grid @ V)*W) @ V.T
        if step >= 7 and len(ii):
            coef, blocks, inv = _complete(U, V, W, ii, jj, loc, grid, coef)
        if step == 24:
            return (G[:3], H[:3], ag*(coef @ B), ah*(coef @ E))
        T = (coef @ B) @ coef.T - (U*(W @ e)) @ U.T
        S = (coef @ E) @ coef.T - (U*W.sum(axis=1)) @ U.T
        D = (coef.T @ P) @ coef - (V*(d @ W)) @ V.T
        F = (coef.T @ R) @ coef - (V*W.sum(axis=0)) @ V.T
        if step >= 7 and len(ii):
            _uncertainty(blocks, inv, V[jj], loc, V, e, P, R, T, S, D, F)
        G, ag, unused = _update(G, A, g, bins, T, D, ag, 0,
                                [11., 12., 7., 9.])
        H, ah, adjust = _update(H, C, h, bins, S, F, ah, m,
                                [20., 20., 10., 15.])
        rho = noise + noise*noise*np.diag(S)/8.
        avg = max(.0005, np.mean(rho))
        if step < 7:
            noise = np.ones(m)*max(.003, avg*adjust)
        else:
            noise = np.maximum(.0005, adjust*(8.*rho + 7.*avg)/15.)

def _softlog(x):
    t = x/14.
    return np.where(t >= 0., 1., -1.)*np.log(np.abs(t)+np.sqrt(1.+t*t))

def fit(X, y):
    codes = _encode(X)
    key = (codes[:, 0]*12 + codes[:, 1])*4 + codes[:, 2]
    order = np.argsort(key*8 + codes[:, 3])
    ids, rows = np.unique(key[order], return_inverse=True)
    groups = np.column_stack((ids//48, (ids//4)%12, ids%4))
    base = codes[order, 3]
    target = y[order]
    z = _softlog(target+6.) - _softlog(102.-target)
    center = float(np.mean(z))
    scale = float(max(1.e-8, np.std(z)))
    model = _joint(groups, rows, base, (z-center)/scale)
    return ((center, scale, model), (), (groups,))

def predict(state, X):
    learned, buffers, examples = state
    center, scale, model = learned
    G, H, A, B = model
    groups = examples[0]
    codes = _encode(X)
    answer = np.zeros(len(codes))
    for start in range(0, len(codes), 384):
        q = codes[start:start+384]
        K = G[0][q[:, 0, None], groups[None, :, 0]]
        J = H[0][q[:, 0, None], groups[None, :, 0]]
        for j in range(1, 3):
            K *= G[j][q[:, j, None], groups[None, :, j]]
            J *= H[j][q[:, j, None], groups[None, :, j]]
        v = center + scale*(K @ A + J @ B)[np.arange(len(q)), q[:, 3]]
        a = np.exp(np.clip(.5*v, -5., 5.))
        b = 1./a
        value = 48. + (a-b)/(a+b)*np.sqrt(2916.+49.*(a+b)**2)
        answer[start:start+len(q)] = value
    return np.clip(answer, 0., 100.)
