def _encode(X):
    a, b, l, k, s = X.T
    p = np.where(a < 3, a, 3*a - 6 + np.minimum(b, 2))
    return np.column_stack((p, l, s, k))

def _same(x):
    x = np.array(x)
    return (x[:, None] == x[None, :]) * 1.0

def _priors():
    q = _same([0, 1, 2] + [3]*3 + [4]*3 + [5]*3 + [6]*3)
    b = _same([2]*3 + [0, 1, 3]*4)
    f = _same([2, 0, 1] + [0, 1, 2]*4)
    r = _same([0]*3 + [1]*12)
    l = _same([0, 1, 2, 1, 3, 3, 0, 4, 4, 5, 6, 6])
    k = _same([0, 1, 2, 3, 3, 2, 3, 4])
    a = [.25 + .23*q + .16*b + .08*f + .06*r + .22*np.eye(15),
         .49 + .10*l + .41*np.eye(12),
         .67 + .33*np.eye(4),
         .951 + .012*k + .037*np.eye(8)]
    c = [.17 + .18*q + .16*b + .07*f + .42*np.eye(15),
         .30 + .10*l + .60*np.eye(12),
         .35 + .65*np.eye(4),
         .12 + .10*k + .78*np.eye(8)]
    return a, c

def _moment(M, H, n, prior, strength):
    E = M + (M @ H @ M) / n
    E = (E + E.T) * .5
    scale = max(1.e-9, np.trace(E)/len(M))
    return (n*E/scale + strength*prior)/(n+strength), scale

def _update(K, prior, pieces, bins, T, D, amp, extra, strength):
    count = 5760.0
    full = amp*pieces[0]*pieces[1]*pieces[2]
    ratio = max(.05, 1.0 + np.sum(T*full)/count)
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
    n = 720.0 + extra
    rb = max(.05, 1.0 + np.sum(D*K[3])/(8*n))
    P, s = _moment(K[3], D, n, prior[3], strength[3])
    new.append(P)
    adjust = s/rb
    factor *= adjust
    return new, amp*min(2.5, max(.4, factor)), adjust

def _joint(groups, rows, base, response, priors):
    m = len(groups)
    grid = np.zeros((m, 8))
    grid[rows, base] = response
    seen = np.zeros((m, 8))
    seen[rows, base] = 1.
    ii, jj = np.where(seen == 0)
    if len(ii):
        means = grid.sum(axis=1)/seen.sum(axis=1)
        diff = (grid - means[:, None])*seen
        offsets = diff.sum(axis=0)/np.maximum(1., seen.sum(axis=0))
        grid[ii, jj] = means[ii] + offsets[jj]
    A, C = priors
    G = list(A)
    H = list(C)
    ag, ah, noise = 1.0, .065, .024
    ix = [groups[:, j] for j in range(3)]
    bins = [(v[:, None]*len(G[j]) + v[None, :]).ravel()
            for j, v in enumerate(ix)]
    eye = np.eye(m)
    for step in range(53):
        g = [G[j][v[:, None], v[None, :]] for j, v in enumerate(ix)]
        h = [H[j][v[:, None], v[None, :]] for j, v in enumerate(ix)]
        P = ag*g[0]*g[1]*g[2]
        R = ah*h[0]*h[1]*h[2] + noise*eye
        B = G[3]
        E = H[3]
        d, U = la.eigh(P, R, check_finite=False)
        e, V = la.eigh(B, E, check_finite=False)
        d = np.maximum(0., d)
        e = np.maximum(0., e)
        W = 1.0/(1.0 + d[:, None]*e[None, :])
        Z = U.T @ grid @ V
        corrections = []
        if 0 < len(ii) <= 32:
            M = (U[ii, :, None]*V[jj, None, :]).reshape(len(ii), -1)
            MW = M*W.ravel()[None, :]
            L = la.cholesky(MW @ M.T, lower=True, check_finite=False)
            delta = la.cho_solve((L, True), MW @ Z.ravel(),
                                 check_finite=False)
            Z = Z - (delta @ M).reshape(m, 8)
            if step < 52:
                Q = la.solve_triangular(L, MW, lower=True,
                                        check_finite=False)
                for t in Q:
                    corrections.append(U @ t.reshape(m, 8) @ V.T)
        coef = U @ (Z*W) @ V.T
        if step == 52:
            return (G[:3], H[:3], ag*(coef @ B), ah*(coef @ E))
        T = (coef @ B) @ coef.T - (U*(W @ e)) @ U.T
        S = (coef @ E) @ coef.T - (U*W.sum(axis=1)) @ U.T
        D = (coef.T @ P) @ coef - (V*(d @ W)) @ V.T
        F = (coef.T @ R) @ coef - (V*W.sum(axis=0)) @ V.T
        for J in corrections:
            T += (J @ B) @ J.T
            S += (J @ E) @ J.T
            D += (J.T @ P) @ J
            F += (J.T @ R) @ J
        G, ag, unused = _update(G, A, g, bins, T, D, ag, 0,
                                [12., 13., 8., 10.])
        H, ah, adjust = _update(H, C, h, bins, S, F, ah, m,
                                [22., 22., 12., 17.])
        nr = 1.0 + noise*np.trace(S)/(8*m)
        noise = max(.0003, noise*min(2., max(.5, nr*adjust)))

def _softlog(x):
    t = x/8.
    return np.where(t >= 0., 1., -1.)*np.log(np.abs(t)+np.sqrt(1.+t*t))

def fit(X, y):
    codes = _encode(X)
    key = (codes[:, 0]*12 + codes[:, 1])*4 + codes[:, 2]
    order = np.argsort(key*8 + codes[:, 3])
    ids, rows = np.unique(key[order], return_inverse=True)
    groups = np.column_stack((ids//48, (ids//4)%12, ids%4))
    base = codes[order, 3]
    target = y[order]
    priors = _priors()
    models = []
    for mode in range(2):
        if mode == 0:
            z = target
            center = .5*np.mean(z)
        else:
            z = _softlog(target) - _softlog(110.-target)
            center = np.mean(z)
        scale = max(1.e-8, np.std(z))
        model = _joint(groups, rows, base, (z-center)/scale, priors)
        models.append((float(center), float(scale), model))
    return (models, (), (groups,))

def predict(state, X):
    models, buffers, examples = state
    groups = examples[0]
    codes = _encode(X)
    answer = np.zeros(len(codes))
    for start in range(0, len(codes), 384):
        q = codes[start:start+384]
        base = q[:, 3]
        pos = np.arange(len(q))
        out = np.zeros(len(q))
        for mode, item in enumerate(models):
            center, scale, model = item
            G, H, A, B = model
            K = G[0][q[:, 0, None], groups[None, :, 0]]
            J = H[0][q[:, 0, None], groups[None, :, 0]]
            for j in range(1, 3):
                K *= G[j][q[:, j, None], groups[None, :, j]]
                J *= H[j][q[:, j, None], groups[None, :, j]]
            v = center + scale*(K @ A + J @ B)[pos, base]
            if mode == 0:
                out += .39*v
            else:
                a = np.exp(np.clip(.5*v, -5., 5.))
                b = 1./a
                value = 55. + (a-b)/(a+b)*np.sqrt(3025.+16.*(a+b)**2)
                out += .61*value
        answer[start:start+len(q)] = out
    return np.clip(answer, 0., 100.)
