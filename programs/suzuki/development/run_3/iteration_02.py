def _coords(X):
    q = X[:, 0]
    a = np.where(q < 3, 4, q - 3)
    b = np.where(q < 3, (q + 2) % 3, np.minimum(X[:, 1], 2))
    return (a, b, X[:, 2], X[:, 4])

def _helmert(n):
    h = np.zeros((n, n - 1))
    for j in range(1, n):
        v = 1.0 / math.sqrt(j * (j + 1))
        h[:j, j - 1] = v
        h[j, j - 1] = -j * v
    return h

def _prior():
    dims = (5, 3, 12, 4)
    groups = (
        ((.65, (0, 1, 2, 3)), (.75, (0, 2))),
        ((1.15, (0, 1)),),
        ((.4, (0, 1, 3, 6, 7, 8)), (.8, (7, 8)),
         (.5, (1, 3, 6)), (.7, (4, 5)), (.45, (9, 10, 11)),
         (.65, (10, 11))),
        ((.5, (0, 1)), (.35, (0, 1, 3)))
    )
    hs = []
    pri = []
    for n, gs in zip(dims, groups):
        h = _helmert(n)
        c = np.eye(n)
        for w, g in gs:
            v = np.zeros(n)
            v[list(g)] = 1.0
            c += w * v[:, None] * v[None, :]
        c = h.T @ c @ h
        i = np.arange(n - 1)
        hs.append(h)
        pri.append(c * ((n - 1) / np.sum(c[i, i])))
    return hs, pri

def _basis(hs, covs):
    factors = []
    g = np.ones((1, 1))
    for h, c in zip(hs, covs):
        n = len(h)
        f = np.empty((n, n))
        f[:, 0] = 1.0 / math.sqrt(n)
        f[:, 1:] = h @ la.cholesky(c, lower=True)
        factors.append(f)
        g = (g[:, None, :, None] * f[None, :, None, :]).reshape(
            len(g) * n, len(g) * n)
    return tuple(factors), g

def _moments(t, counts, noise, hs, prior):
    dims = (5, 3, 12, 4)
    r = np.arange(720)
    mask = (8 * (r >= 144) + 4 * (r % 144 >= 48)
            + 2 * (r % 48 >= 4) + 1 * (r % 4 > 0))
    pool = 1.0 * (np.arange(16)[:, None] == mask[None, :])
    ranks = np.sum(pool, axis=1)
    p = t.shape[1]
    if p == 1:
        masses = np.array([1.0, .03, .145, .045, .12, .068, .035, .021,
                           .23, .048, .085, .04, .045, .027, .027, .017])
        init = 720.0 * masses / ranks + .009
        degrees = .75 + .033 * ranks
        present = counts > 0
    else:
        masses = np.array([.14, .118, .046, .029, .085, .064, .012, .009,
                           .043, .031, .019, .011, .012, .009, .009, .006])
        init = 720.0 * masses / ranks + .35
        degrees = .45 + .054 * ranks
        present = counts > 1
    inds = []
    stride = 720
    for n in dims:
        stride = stride // n
        v = np.arange(720 // n)
        u = (v // stride) * n * stride + v % stride
        inds.append(u[None, 1:] + np.arange(1, n)[:, None] * stride)
    covs = list(prior)
    amp = init.copy()
    obs = r[present]
    miss = r[counts == 0]
    if len(miss) == 0:
        miss = r
    oi = np.arange(len(obs))
    for step in range(13):
        factors, g = _basis(hs, covs)
        spec = amp[mask]
        w = g[obs]
        k = w * spec
        C = k @ w.T
        C[oi, oi] += noise[obs] + 1.e-7
        L = la.cholesky(C, lower=True, check_finite=False)
        R = la.solve_triangular(L, k, lower=True, check_finite=False)
        if step == 12:
            gm = g[miss]
            proj = R @ gm.T
            vv = (np.sum((gm * gm) @ spec) - np.sum(proj * proj)) / len(miss)
            return factors, g, spec, max(0.0, vv), covs
        z = la.solve_triangular(L, t[obs], lower=True, check_finite=False)
        post = R.T @ z
        E = (post @ post.T) / p - R.T @ R
        E[r, r] += spec
        ss = pool @ E[r, r]
        fresh = (ss + degrees * init) / (ranks + degrees)
        fresh = np.maximum(fresh, 1.e-6)
        if p == 1:
            fresh[0] = init[0]
        nextcov = []
        for j, ij in enumerate(inds):
            n = dims[j] - 1
            e = E[ij[:, None, :], ij[None, :, :]]
            sc = 1.0 / fresh[mask[ij[0]]]
            A = np.sum(e * sc[None, None, :], axis=2)
            B = la.cholesky(covs[j], lower=True)
            H = B @ A @ B.T
            H = (H + H.T) * .5
            strength = .19 * len(sc) + .72 * n
            if p > 1:
                strength = .25 * len(sc) + .6 * n
            H += strength * prior[j]
            ii = np.arange(n)
            H *= n / np.sum(H[ii, ii])
            nextcov.append(.23 * covs[j] + .77 * H)
        covs = nextcov
        amp = .15 * amp + .85 * fresh

def _basefactor(res, seen):
    h = _helmert(8)
    N = np.maximum(seen.T @ seen, 1.0)
    s = (res * res).T @ seen
    v = res.T @ seen
    D = (s + s.T - 2.0 * (res.T @ res)) / N - ((v - v.T) / N) ** 2
    C = -.5 * (h.T @ D @ h)
    vals, U = la.eigh((C + C.T) * .5)
    vals = np.maximum(vals, .055 * max(1.e-8, np.mean(vals)))
    vals = .81 * vals / np.mean(vals) + .19
    return (h @ U) * np.sqrt(vals)

def _learn(m, d, counts, seen, values, hs, pri):
    center = float(np.mean(values))
    scale = max(1.e-7, float(np.std(values)))
    z = (values - center) / scale
    nav = np.maximum(counts, 1.0)
    residual = np.zeros((720, 8))
    residual[m, d] = z
    av = np.sum(residual, axis=1) / nav
    residual -= av[:, None] * seen
    tau = max(1.e-5, float(np.sum(residual * residual)) /
              max(1, len(m) - int(np.sum(counts > 0))))
    noise = tau * (8.0 - counts) / (8.0 * nav)
    fm, gm, am, vm, cm = _moments(av[:, None], counts, noise, hs, pri)
    h = _helmert(8)
    den = np.maximum(counts - 1.0, 1.0)
    bt = (residual @ h) * (7.0 / math.sqrt(tau) / den)[:, None]
    bp = [.66 * a + .34 * b for a, b in zip(pri, cm)]
    fb, gb, ab, vb, cb = _moments(bt, counts, (8.0 - counts) / den, hs, bp)
    fd = _basefactor(residual, seen)
    KD = fd @ fd.T
    KM = (gm * am) @ gm.T
    ab = ab * tau
    KB = (gb * ab) @ gb.T
    n = len(m)
    C = np.empty((n, n), order='F')
    for start in range(0, n, 192):
        sl = slice(start, start + 192)
        u = m[sl, None]
        C[sl] = KM[u, m] + KB[u, m] * KD[d[sl, None], d]
    ii = np.arange(n)
    C[ii, ii] += .0018 + .045 * tau
    chol = la.cho_factor(C, lower=True, overwrite_a=True, check_finite=False)
    alpha = la.cho_solve(chol, z, check_finite=False)
    w0 = am * (gm[m].T @ alpha)
    w1 = ab[:, None] * (gb[m].T @ (alpha[:, None] * fd[d]))
    uncertainty = scale * scale * (vm + tau * .875 * vb)
    return (fm, fb, fd, w0, w1, center, scale, uncertainty)

def fit(X, y):
    a, b, l, s = _coords(X)
    m = ((a * 3 + b) * 12 + l) * 4 + s
    d = X[:, 3]
    seen = np.zeros((720, 8))
    seen[m, d] = 1.0
    counts = np.sum(seen, axis=1)
    hs, pri = _prior()
    q = np.clip(y, 0.0, 100.0)
    t = np.log((q + 4.0) / (110.0 - q))
    t = t + (y - q) * (1.0 / (q + 4.0) + 1.0 / (110.0 - q))
    root = np.sqrt(q + 6.0)
    u = root + (y - q) / (2.0 * root)
    first = _learn(m, d, counts, seen, t, hs, pri)
    second = _learn(m, d, counts, seen, u, hs, pri)
    return ((first, second), (), ())

def _features(f, ix):
    A = f[0][ix[0]]
    for j in range(1, 4):
        A = (A[:, :, None] * f[j][ix[j], None, :]).reshape(len(A), -1)
    return A

def _latent(model, ix, d):
    fm, fb, fd, w0, w1, center, scale, var = model
    mean = _features(fm, ix) @ w0
    change = _features(fb, ix) @ w1
    return center + scale * (mean + np.sum(change * fd[d], axis=1))

def _inverse(x):
    return 114.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))) - 4.0

def predict(state, X):
    first, second = state[0]
    ans = np.empty(len(X))
    delta = math.sqrt(3.0 * first[7])
    for start in range(0, len(X), 384):
        sl = slice(start, start + 384)
        coords = _coords(X[sl])
        d = X[sl, 3]
        v = _latent(first, coords, d)
        p = (4.0 * _inverse(v) + _inverse(v + delta) + _inverse(v - delta)) / 6.0
        u = _latent(second, coords, d)
        q = np.maximum(u, 0.0) ** 2 + second[7] - 6.0
        ans[sl] = .61 * p + .39 * q
    return np.clip(ans, 0.0, 100.0)
