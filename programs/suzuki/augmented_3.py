def _partners(X):
    q = X[:, 0]
    return np.where(q < 3, 12+q, 3*(q-3)+np.minimum(X[:, 1], 2))

def _env(p, s):
    return 4*np.where(p < 12, p%3, 3)+s

def _h(n):
    a = np.zeros((n, n-1))
    for j in range(1, n):
        v = 1.0/math.sqrt(j*(j+1))
        a[:j, j-1] = v
        a[j, j-1] = -j*v
    return a

def _norm(A):
    i = np.arange(len(A))
    return (A+A.T)*(.5*len(A)/np.sum(A[i, i]))

def _chem():
    Q = np.zeros((15, 15))
    Q[:12, 0] = 1.0/math.sqrt(12)
    Q[12:, 1] = 1.0/math.sqrt(3)
    a, b = _h(4), _h(3)
    i = np.arange(12)
    Q[:12, 2:5] = a[i//3]/math.sqrt(3)
    Q[:12, 5:7] = b[i%3]/2.0
    Q[:12, 7:13] = (a[i//3, :, None]*b[i%3, None, :]).reshape(12, 6)
    Q[12:, 13:] = b
    K = np.eye(4)
    K[1, 1], K[3, 3] = 2.5, 1.4
    K[0, 2], K[2, 0] = .62, .62
    A = _norm(a.T @ K @ a)
    B = _norm(np.eye(2)+1.85*b[2, :, None]*b[2, None, :])
    D = _norm(np.eye(2)+.65*b[0, :, None]*b[0, None, :])
    C = np.eye(15)
    C[2:5, 2:5] = A
    C[5:7, 5:7] = B
    C[13:, 13:] = D
    AB = (A[:, None, :, None]*B[None, :, None, :]).reshape(6, 6)
    C[7:13, 7:13] = .6*np.eye(6)+.4*AB
    C[0, 1], C[1, 0] = .74, .74
    C[1, 2:5] = .21*(A @ a[0])/math.sqrt(a[0] @ A @ a[0])
    C[2:5, 1] = C[1, 2:5]
    C[5:7, 13:] = .16*(b[[2, 0, 1]].T @ b)
    C[13:, 5:7] = C[5:7, 13:].T
    return Q, [w*C+(1-w)*np.eye(15) for w in (.8, .85, 1., .65)]

def _prior():
    groups = (
        ((.4, (0, 1, 3, 6, 7, 8)), (.9, (7, 8)), (.25, (0, 6, 11)),
         (.55, (1, 3, 6)), (.75, (4, 5)), (.4, (9, 10, 11)), (.7, (10, 11))),
        ((.5, (0, 1)), (.35, (0, 1, 3)))
    )
    hs, pri = [], []
    for n, gs in zip((12, 4), groups):
        h, c = _h(n), np.eye(n)
        for w, g in gs:
            v = np.zeros(n)
            v[list(g)] = 1.0
            c += w*v[:, None]*v[None, :]
        hs.append(h*math.sqrt(n/(n-1)))
        pri.append(_norm(h.T @ c @ h))
    return hs, pri

def _structure(hs, covs, slopes, roots, Q, kind, spread):
    fs = []
    for h, c, s in zip(hs, covs, slopes):
        f = np.ones((len(h), len(h)))
        f[:, 0] += h @ s
        f[:, 1:] = h @ la.cholesky(c, lower=True)
        fs.append(f)
    F = (fs[0][:, None, :, None]*fs[1][None, :, None, :]).reshape(48, 48)
    V = np.array([(Q @ z).T for z in roots])[kind].T
    V[:, :, 1:] *= spread[:, None, None]
    G = (V[:, None, :, :]*F[None, :, None, :]).reshape(720, 720)
    return tuple(fs), V, G

def _corr(E, ij, old, target, p):
    B = la.cholesky(old, lower=True)
    e = E[ij[:, None, :], ij[None, :, :]]
    A = B @ np.sum(e, axis=2) @ B.T
    w = .13*ij.shape[1]+.65*len(old)
    if p > 1:
        w = .19*ij.shape[1]+.55*len(old)
    return .24*old+.76*_norm(A+w*target)

def _slope(E, roots, old, cov, h, axis):
    if axis == 0:
        positions, offsets = np.arange(4), 4*np.arange(1, 12)
        src, dst = (0, 1), (2, 3)
    else:
        positions, offsets = 4*np.arange(12), np.arange(1, 4)
        src, dst = (0, 2), (1, 3)
    num, den = np.zeros(len(old)), 0.0
    for j in range(2):
        A = la.solve_triangular(roots[dst[j]], roots[src[j]], lower=True)
        if j == 0:
            pos = positions[:1]
        else:
            pos = positions[1:]
        for k in pos:
            i = 48*np.arange(15)+k
            v = i[None, :]+offsets[:, None]
            D = E[i[:, None], i[None, :]]
            T = E[v[:, :, None], i[None, None, :]]
            den += np.sum((A @ D)*A)
            num += np.sum(np.sum(T*A[None, :, :], axis=2), axis=1)
    B = la.cholesky(cov, lower=True)
    s = (den*old+B @ num)/(den+82.0)
    s *= min(1.0, .72/max(1.e-8, np.max(np.abs(h @ s))))
    return .25*old+.75*s

def _scaled(C, a, pg):
    v = np.sqrt(a[pg])
    return C*v[:, None]*v[None, :]

def _moments(t, counts, noise, hs, pri, chem, spread):
    Q, shapes = chem
    p = t.shape[1]
    if p == 1:
        initial = np.array([
            [12., 3., .84, .75, .075, .085],
            [.40, .13, .175, .40, .055, .080],
            [1.82, .40, .32, .16, .060, .080],
            [.56, .14, .15, .10, .042, .062]])
        present = counts > 0
    else:
        initial = np.array([
            [1.82, .5, .19, .52, .036, .10],
            [1.5, .44, .15, .41, .045, .10],
            [.65, .23, .14, .13, .085, .105],
            [.55, .27, .22, .22, .20, .22]])
        present = counts > 1
    pg = np.array([0, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5])
    pool = 1.0*(np.arange(6)[:, None] == pg[None, :])
    ranks = np.sum(pool, axis=1)
    pair = [_scaled(c, a, pg) for c, a in zip(shapes, initial)]
    v, ii = np.arange(48), np.arange(15)
    kind = 2*(v >= 4)+1*(v%4 > 0)
    idx = ii[:, None]*48+v[None, :]
    u = (ii[:, None]*48+np.arange(4)[None, :]).reshape(1, 60)
    il = 4*np.arange(1, 12)[:, None]+u[:, 1:]
    isv = np.arange(1, 4)[:, None]+4*np.arange(1, 180)[None, :]
    covs, slopes = list(pri), [np.zeros(11), np.zeros(3)]
    r = np.arange(720)
    obs, miss = r[present], r[counts == 0]
    oi = np.arange(len(obs))
    if len(miss) == 0:
        miss = r
    for step in range(14):
        roots = [la.cholesky(c, lower=True) for c in pair]
        fs, V, G = _structure(hs, covs, slopes, roots, Q, kind, spread)
        w = G[obs]
        C = w @ w.T
        C[oi, oi] += noise[obs]+1.e-7
        L = la.cholesky(C, lower=True, check_finite=False)
        R = la.solve_triangular(L, w, lower=True, check_finite=False)
        if step == 13:
            gm = G[miss]
            proj = R @ gm.T
            vv = np.maximum(0., np.sum(gm*gm, axis=1)-np.sum(proj*proj, axis=0))
            mat = 1.0*(ii[:, None] == (miss//48)[None, :])
            var = (mat @ vv+6.0*np.mean(vv))/(np.sum(mat, axis=1)+6.0)
            return fs, V, G, var, covs
        z = la.solve_triangular(L, t[obs], lower=True, check_finite=False)
        post = R.T @ z
        E = (post @ post.T)/p-R.T @ R
        E[r, r] += 1.0
        block = E[idx[:, None, :], idx[None, :, :]]
        newpair = []
        for j in range(4):
            sel = v[kind == j]
            m, B = len(sel), roots[j]
            S = B @ (np.sum(block[:, :, sel], axis=2)/m) @ B.T
            S = .5*(S+S.T)
            if p == 1:
                strength, rho = 1.0+.045*m*ranks, m/(m+16.0)
            else:
                strength, rho = .55+.055*m*ranks, m/(m+11.0)
            a = m*(pool @ S[ii, ii])+strength*initial[j]
            a = np.maximum(a/(m*ranks+strength), 1.e-6)
            if p == 1 and j == 0:
                a[:2] = initial[0, :2]
            A = rho*S+(1.0-rho)*_scaled(shapes[j], a, pg)
            newpair.append(.16*pair[j]+.84*A)
        pair = newpair
        slopes = [_slope(E, roots, slopes[j], covs[j], hs[j], j) for j in range(2)]
        covs = [_corr(E, il, covs[0], pri[0], p),
                _corr(E, isv, covs[1], pri[1], p)]

def _bcov(res, seen, h):
    N = np.maximum(seen.T @ seen, 1.0)
    s, v = (res*res).T @ seen, res.T @ seen
    D = (s+s.T-2.0*(res.T @ res))/N-((v-v.T)/N)**2
    C = -.5*(h.T @ D @ h)
    vals, U = la.eigh((C+C.T)*.5)
    vals = np.maximum(vals, .06*max(1.e-8, np.mean(vals)))
    return (U*(vals/np.mean(vals))) @ U.T

def _basefactor(res, seen, env):
    h = _h(8)
    common = .39*_bcov(res, seen, h)+.18*np.eye(7)
    ss, bb = [], []
    for i in range(4):
        s, b = env%4 == i, env//4 == i
        ss.append(.25*_bcov(res[s], seen[s], h))
        bb.append(.18*_bcov(res[b], seen[b], h))
    fd, fi = [], []
    for b in bb:
        for s in ss:
            v, U = la.eigh(common+b+s)
            T = h @ U
            fd.append((T*np.sqrt(v)) @ U.T)
            fi.append((T/np.sqrt(v)) @ U.T)
    return np.array(fd), np.array(fi)

def _coef(V, a):
    return np.sum(V[:, :, :, None]*a.reshape(1, 15, 48, -1), axis=1)

def _learn(m, d, counts, seen, values, hs, pri, chem):
    center = float(np.mean(values))
    scale = max(1.e-7, float(np.std(values)))
    z = (values-center)/scale
    nav, den = np.maximum(counts, 1.0), np.maximum(counts-1.0, 1.0)
    res = np.zeros((720, 8))
    res[m, d] = z
    av = np.sum(res, axis=1)/nav
    e = res-av[:, None]*seen
    rr = np.arange(720)
    gp = 1.0*(np.arange(4)[:, None] == (rr%4)[None, :])
    mid = (gp @ av)/np.maximum(1.0, gp @ (1.0*(counts > 0)))
    v = (av-mid[rr%4])*(counts > 1)
    num = gp @ (e*(7.0*v/den)[:, None])
    sq = gp @ (v*v)
    overall = np.sum(num, axis=0)/(np.sum(sq)+90.0)
    gain = 1.0+(num+110.0*overall)/(sq[:, None]+135.0)
    amp = gain[rr%4]
    av = av*nav/np.maximum(.4, np.sum(amp*seen, axis=1))
    res -= av[:, None]*amp*seen
    ss = np.sum(res*res, axis=1)
    df = np.maximum(counts-1.0, 0.0)
    tau = max(1.e-5, float(np.sum(ss))/max(1.0, float(np.sum(df))))
    lv = np.sum(ss.reshape(15, 48), axis=1)+65.0*tau
    lv /= np.sum(df.reshape(15, 48), axis=1)+65.0
    local = lv[rr//48]
    noise = local*(8.0-counts)/(8.0*nav)+.003+.04*local
    a = av.reshape(15, 48)
    n = np.maximum(1, np.sum((counts > 0).reshape(15, 48), axis=1))
    v = np.sum(a*a, axis=1)/n-(np.sum(a, axis=1)/n)**2
    spread = np.sqrt((.32+v)/(.32+np.mean(v)))
    fm, Vm, gm, vm, cm = _moments(av[:, None], counts, noise, hs, pri, chem, spread)
    env = _env(rr//48, rr%4)
    fd, fi = _basefactor(res, seen, env)
    bt = np.sum(res[:, :, None]*fi[env], axis=1)*(7.0/math.sqrt(tau)/den)[:, None]
    bp = [.68*a+.32*b for a, b in zip(pri, cm)]
    bn = ((8.0-counts)/den+.09)*local/tau
    spread = np.sqrt(.45+.55*lv/tau)
    fb, Vb, gb, vb, cb = _moments(bt, counts, bn, hs, bp, chem, spread)
    base = fd[env[m], d]
    KM = gm @ gm.T
    KM[rr, rr] += .003+.028*local
    KB = tau*(gb @ gb.T)
    n, g = len(m), gain[m%4, d]
    C = np.empty((n, n), order='F')
    for start in range(0, n, 192):
        sl = slice(start, start+192)
        u = m[sl, None]
        C[sl] = KM[u, m]*g[sl, None]*g+KB[u, m]*(base[sl] @ base.T)
    ii = np.arange(n)
    C[ii, ii] += .002+.125*local[m]
    ch = la.cho_factor(C, lower=True, overwrite_a=True, check_finite=False)
    alpha = la.cho_solve(ch, z, check_finite=False)
    w0 = _coef(Vm, gm[m].T @ (alpha*g))[:, :, 0].copy()
    w1 = _coef(Vb, tau*(gb[m].T @ (alpha[:, None]*base)))
    unc = scale*scale*(vm+tau*.875*vb+.003+.12*lv)
    return (fm, fb, fd, w0, w1, center, scale, unc, gain)

def fit(X, y):
    m = _partners(X)*48+X[:, 2]*4+X[:, 4]
    d = X[:, 3]
    seen = np.zeros((720, 8))
    seen[m, d] = 1.0
    counts = np.sum(seen, axis=1)
    hs, pri = _prior()
    chem = _chem()
    q = np.clip(y, 0.0, 100.0)
    t = np.log((q+5.0)/(111.0-q))
    t += (y-q)*(1.0/(q+5.0)+1.0/(111.0-q))
    first = _learn(m, d, counts, seen, t, hs, pri, chem)
    second = _learn(m, d, counts, seen, y, hs, pri, chem)
    return ((first, second), (), ())

def _features(f, X):
    a, b = f[0][X[:, 2]], f[1][X[:, 4]]
    return (a[:, :, None]*b[:, None, :]).reshape(len(X), 48)

def _latent(model, X, p):
    fm, fb, fd, w0, w1, center, scale, unc, gain = model
    mean = np.sum(_features(fm, X)*w0[p], axis=1)
    mean *= gain[X[:, 4], X[:, 3]]
    change = np.sum(_features(fb, X)[:, :, None]*w1[p], axis=1)
    base = fd[_env(p, X[:, 4]), X[:, 3]]
    return center+scale*(mean+np.sum(change*base, axis=1))

def _inverse(x):
    return np.clip(116.0/(1.0+np.exp(-np.clip(x, -40.0, 40.0)))-5.0, 0., 100.)

def predict(state, X):
    first, second = state[0]
    ans = np.empty(len(X))
    for start in range(0, len(X), 512):
        sl = slice(start, start+512)
        x = X[sl]
        p = _partners(x)
        delta = np.sqrt(3.0*first[7][p])
        v = _latent(first, x, p)
        a = (4.0*_inverse(v)+_inverse(v+delta)+_inverse(v-delta))/6.0
        u = _latent(second, x, p)
        h = np.sqrt(3.0*second[7][p])
        b = (4.0*np.clip(u, 0., 100.)+np.clip(u+h, 0., 100.)+np.clip(u-h, 0., 100.))/6.0
        ans[sl] = .55*a+.45*b
    return np.clip(ans, 0.0, 100.0)
