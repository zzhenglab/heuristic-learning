def _partners(X):
    q = X[:, 0]
    return np.where(q < 3, 12 + q, 3 * (q - 3) + np.minimum(X[:, 1], 2))

def _h(n):
    a = np.zeros((n, n - 1))
    for j in range(1, n):
        v = 1.0 / math.sqrt(j * (j + 1))
        a[:j, j - 1] = v
        a[j, j - 1] = -j * v
    return a

def _pairbasis():
    Q = np.zeros((15, 15))
    Q[:, 0] = 1.0 / math.sqrt(15)
    Q[:12, 1] = 1.0 / math.sqrt(60)
    Q[12:, 1] = -4.0 / math.sqrt(60)
    a = _h(4)
    b = _h(3)
    i = np.arange(12)
    Q[:12, 2:5] = a[i // 3] / math.sqrt(3)
    Q[:12, 5:7] = b[i % 3] / 2.0
    Q[:12, 7:13] = (a[i // 3, :, None] * b[i % 3, None, :]).reshape(12, 6)
    Q[12:, 13:] = b
    return Q

def _prior():
    groups = (
        ((.4, (0, 1, 3, 6, 7, 8)), (.85, (7, 8)),
         (.55, (1, 3, 6)), (.75, (4, 5)), (.4, (9, 10, 11)),
         (.7, (10, 11))),
        ((.5, (0, 1)), (.35, (0, 1, 3)))
    )
    hs = []
    pri = []
    for n, gs in zip((12, 4), groups):
        h = _h(n)
        c = np.eye(n)
        for w, g in gs:
            v = np.zeros(n)
            v[list(g)] = 1.0
            c += w * v[:, None] * v[None, :]
        c = h.T @ c @ h
        i = np.arange(n - 1)
        hs.append(h * math.sqrt(n / (n - 1)))
        pri.append(c * ((n - 1) / np.sum(c[i, i])))
    return hs, pri

def _structure(hs, covs, slopes, roots, Q, kind):
    fs = []
    for h, c, s in zip(hs, covs, slopes):
        f = np.ones((len(h), len(h)))
        f[:, 0] += h @ s
        f[:, 1:] = h @ la.cholesky(c, lower=True)
        fs.append(f)
    F = (fs[0][:, None, :, None] * fs[1][None, :, None, :]).reshape(48, 48)
    V = np.array([(Q @ z).T for z in roots])[kind].T
    G = (V[:, None, :, :] * F[None, :, None, :]).reshape(720, 720)
    return tuple(fs), V, G

def _updatecorr(E, ij, old, target, p):
    n = len(old)
    B = la.cholesky(old, lower=True)
    e = E[ij[:, None, :], ij[None, :, :]]
    A = B @ np.sum(e, axis=2) @ B.T
    A = .5 * (A + A.T)
    strength = .13 * ij.shape[1] + .65 * n
    if p > 1:
        strength = .19 * ij.shape[1] + .55 * n
    A += strength * target
    i = np.arange(n)
    A *= n / np.sum(A[i, i])
    return .24 * old + .76 * A

def _slope(E, roots, old, cov, h, axis):
    if axis == 0:
        positions = np.arange(4)
        offsets = 4 * np.arange(1, 12)
        src = (0, 1)
        dst = (2, 3)
    else:
        positions = 4 * np.arange(12)
        offsets = np.arange(1, 4)
        src = (0, 2)
        dst = (1, 3)
    num = np.zeros(len(old))
    den = 0.0
    for j in range(2):
        A = la.solve_triangular(roots[dst[j]], roots[src[j]], lower=True)
        if j == 0:
            pos = positions[:1]
        else:
            pos = positions[1:]
        for k in pos:
            i = 48 * np.arange(15) + k
            v = i[None, :] + offsets[:, None]
            D = E[i[:, None], i[None, :]]
            T = E[v[:, :, None], i[None, None, :]]
            den += np.sum((A @ D) * A)
            num += np.sum(np.sum(T * A[None, :, :], axis=2), axis=1)
    B = la.cholesky(cov, lower=True)
    s = (den * old + B @ num) / (den + 82.0)
    s *= min(1.0, .72 / max(1.e-8, np.max(np.abs(h @ s))))
    return .25 * old + .75 * s

def _moments(t, counts, noise, hs, pri, Q):
    p = t.shape[1]
    if p == 1:
        initial = np.array([
            [15., .52, .84, .75, .075, .085],
            [.48, .16, .175, .40, .055, .080],
            [2.16, .23, .32, .16, .060, .080],
            [.67, .12, .15, .10, .045, .065]
        ])
        present = counts > 0
    else:
        initial = np.array([
            [2.12, .41, .19, .52, .036, .10],
            [1.80, .25, .15, .41, .045, .10],
            [.77, .18, .16, .15, .10, .12],
            [.67, .32, .28, .28, .26, .28]
        ])
        present = counts > 1
    pg = np.array([0, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5])
    pool = 1.0 * (np.arange(6)[:, None] == pg[None, :])
    ranks = np.sum(pool, axis=1)
    eye = np.eye(15)
    pair = [eye * row[pg] for row in initial]
    v = np.arange(48)
    kind = 2 * (v >= 4) + 1 * (v % 4 > 0)
    idx = np.arange(15)[:, None] * 48 + v[None, :]
    u = (np.arange(15)[:, None] * 48 + np.arange(4)[None, :]).reshape(1, 60)
    il = 4 * np.arange(1, 12)[:, None] + u[:, 1:]
    isv = np.arange(1, 4)[:, None] + 4 * np.arange(1, 180)[None, :]
    covs = list(pri)
    slopes = [np.zeros(11), np.zeros(3)]
    r = np.arange(720)
    ii = np.arange(15)
    obs = r[present]
    oi = np.arange(len(obs))
    miss = r[counts == 0]
    if len(miss) == 0:
        miss = r
    for step in range(14):
        roots = [la.cholesky(c, lower=True) for c in pair]
        fs, V, G = _structure(hs, covs, slopes, roots, Q, kind)
        w = G[obs]
        C = w @ w.T
        C[oi, oi] += noise[obs] + 1.e-7
        L = la.cholesky(C, lower=True, check_finite=False)
        R = la.solve_triangular(L, w, lower=True, check_finite=False)
        if step == 13:
            gm = G[miss]
            proj = R @ gm.T
            vv = np.maximum(0.0, np.sum(gm * gm, axis=1) - np.sum(proj * proj, axis=0))
            mat = 1.0 * (ii[:, None] == (miss // 48)[None, :])
            var = (mat @ vv + 6.0 * np.mean(vv)) / (np.sum(mat, axis=1) + 6.0)
            return fs, V, G, var, covs
        z = la.solve_triangular(L, t[obs], lower=True, check_finite=False)
        post = R.T @ z
        E = (post @ post.T) / p - R.T @ R
        E[r, r] += 1.0
        block = E[idx[:, None, :], idx[None, :, :]]
        newpair = []
        for j in range(4):
            sel = v[kind == j]
            m = len(sel)
            B = roots[j]
            S = B @ (np.sum(block[:, :, sel], axis=2) / m) @ B.T
            S = .5 * (S + S.T)
            if p == 1:
                strength = 1.0 + .045 * m * ranks
                rho = m / (m + 15.0)
            else:
                strength = .55 + .055 * m * ranks
                rho = m / (m + 10.0)
            a = m * (pool @ S[ii, ii]) + strength * initial[j]
            a = np.maximum(a / (m * ranks + strength), 1.e-6)
            if p == 1 and j == 0:
                a[0] = initial[0, 0]
            A = rho * S + (1.0 - rho) * (eye * a[pg])
            newpair.append(.16 * pair[j] + .84 * A)
        pair = newpair
        slopes = [_slope(E, roots, slopes[j], covs[j], hs[j], j) for j in range(2)]
        covs = [_updatecorr(E, il, covs[0], pri[0], p),
                _updatecorr(E, isv, covs[1], pri[1], p)]

def _basefactor(res, seen):
    h = _h(8)
    N = np.maximum(seen.T @ seen, 1.0)
    s = (res * res).T @ seen
    v = res.T @ seen
    D = (s + s.T - 2.0 * (res.T @ res)) / N - ((v - v.T) / N) ** 2
    C = -.5 * (h.T @ D @ h)
    vals, U = la.eigh((C + C.T) * .5)
    vals = np.maximum(vals, .06 * max(1.e-8, np.mean(vals)))
    vals = .79 * vals / np.mean(vals) + .21
    return (h @ U) * np.sqrt(vals)

def _coef(V, a):
    return np.sum(V[:, :, :, None] * a.reshape(1, 15, 48, -1), axis=1)

def _learn(m, d, counts, seen, values, hs, pri, Q):
    center = float(np.mean(values))
    scale = max(1.e-7, float(np.std(values)))
    z = (values - center) / scale
    nav = np.maximum(counts, 1.0)
    res = np.zeros((720, 8))
    res[m, d] = z
    av = np.sum(res, axis=1) / nav
    den = np.maximum(counts - 1.0, 1.0)
    e = res - av[:, None] * seen
    gp = 1.0 * (np.arange(4)[:, None] == (np.arange(720) % 4)[None, :])
    mid = (gp @ av) / np.maximum(1.0, gp @ (1.0 * (counts > 0)))
    v = (av - mid[np.arange(720) % 4]) * (counts > 1)
    num = gp @ (e * (7.0 * v / den)[:, None])
    sq = gp @ (v * v)
    overall = np.sum(num, axis=0) / (np.sum(sq) + 90.0)
    gain = 1.0 + (num + 110.0 * overall) / (sq[:, None] + 135.0)
    amp = gain[np.arange(720) % 4]
    av = av * nav / np.maximum(.4, np.sum(amp * seen, axis=1))
    res -= av[:, None] * amp * seen
    ss = np.sum(res * res, axis=1)
    df = np.maximum(counts - 1.0, 0.0)
    tau = max(1.e-5, float(np.sum(ss)) / max(1.0, float(np.sum(df))))
    local = np.sum(ss.reshape(15, 48), axis=1) + 65.0 * tau
    local /= np.sum(df.reshape(15, 48), axis=1) + 65.0
    local = local[np.arange(720) // 48]
    noise = local * (8.0 - counts) / (8.0 * nav)
    fm, Vm, gm, vm, cm = _moments(av[:, None], counts, noise, hs, pri, Q)
    bt = (res @ _h(8)) * (7.0 / math.sqrt(tau) / den)[:, None]
    bp = [.68 * a + .32 * b for a, b in zip(pri, cm)]
    bn = (8.0 - counts) * local / (den * tau)
    fb, Vb, gb, vb, cb = _moments(bt, counts, bn, hs, bp, Q)
    fd = _basefactor(res, seen)
    KD = fd @ fd.T
    KM = gm @ gm.T
    KB = tau * (gb @ gb.T)
    n = len(m)
    g = gain[m % 4, d]
    C = np.empty((n, n), order='F')
    for start in range(0, n, 192):
        sl = slice(start, start + 192)
        u = m[sl, None]
        C[sl] = KM[u, m] * g[sl, None] * g + KB[u, m] * KD[d[sl, None], d]
    ii = np.arange(n)
    C[ii, ii] += .0025 + .055 * local[m]
    ch = la.cho_factor(C, lower=True, overwrite_a=True, check_finite=False)
    alpha = la.cho_solve(ch, z, check_finite=False)
    w0 = _coef(Vm, gm[m].T @ (alpha * g))[:, :, 0].copy()
    w1 = _coef(Vb, tau * (gb[m].T @ (alpha[:, None] * fd[d])))
    unc = scale * scale * (vm + tau * .875 * vb)
    return (fm, fb, fd, w0, w1, center, scale, unc, gain)

def fit(X, y):
    m = _partners(X) * 48 + X[:, 2] * 4 + X[:, 4]
    d = X[:, 3]
    seen = np.zeros((720, 8))
    seen[m, d] = 1.0
    counts = np.sum(seen, axis=1)
    hs, pri = _prior()
    Q = _pairbasis()
    q = np.clip(y, 0.0, 100.0)
    t = np.log((q + 5.0) / (111.0 - q))
    t += (y - q) * (1.0 / (q + 5.0) + 1.0 / (111.0 - q))
    first = _learn(m, d, counts, seen, t, hs, pri, Q)
    second = _learn(m, d, counts, seen, y, hs, pri, Q)
    return ((first, second), (), ())

def _features(f, X):
    a = f[0][X[:, 2]]
    b = f[1][X[:, 4]]
    return (a[:, :, None] * b[:, None, :]).reshape(len(X), 48)

def _latent(model, X, p):
    fm, fb, fd, w0, w1, center, scale, unc, gain = model
    mean = np.sum(_features(fm, X) * w0[p], axis=1)
    mean *= gain[X[:, 4], X[:, 3]]
    change = np.sum(_features(fb, X)[:, :, None] * w1[p], axis=1)
    return center + scale * (mean + np.sum(change * fd[X[:, 3]], axis=1))

def _inverse(x):
    return 116.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))) - 5.0

def predict(state, X):
    first, second = state[0]
    ans = np.empty(len(X))
    for start in range(0, len(X), 512):
        sl = slice(start, start + 512)
        x = X[sl]
        p = _partners(x)
        delta = np.sqrt(3.0 * first[7][p])
        v = _latent(first, x, p)
        a = (4.0 * _inverse(v) + _inverse(v + delta) + _inverse(v - delta)) / 6.0
        b = _latent(second, x, p)
        ans[sl] = .55 * a + .45 * b
    return np.clip(ans, 0.0, 100.0)
