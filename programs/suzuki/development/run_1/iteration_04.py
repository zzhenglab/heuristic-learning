def _codes(X):
    a = X[:, 0]
    b = X[:, 1]
    h = np.maximum(a - 2, 0)
    o = np.where(a < 3, a, np.where(b == 3, 0, b + 1))
    p = h * 3 + o
    l = X[:, 2]
    t = X[:, 3]
    s = X[:, 4]
    c = (p * 8 + t) * 4 + s
    return np.array([c, l]).T.copy(), (p * 12 + l) * 32 + t * 4 + s

def _transform(y):
    r = np.clip((y - 52.0) / 53.0, -0.985, 0.985)
    u = r / np.sqrt(2.0 + 2.0 * np.sqrt(1.0 - r * r))
    u = u / np.sqrt(2.0 + 2.0 * np.sqrt(1.0 - u * u))
    p = u
    a = u
    for k in range(1, 11):
        p = p * u * u * ((2 * k - 1) ** 2 / (2 * k * (2 * k + 1)))
        a = a + p
    return 212.0 * a + (y - 52.0 - 53.0 * r) / np.sqrt(1.0 - r * r)

def _reverse(z):
    u = np.clip(z / 53.0, -1.5707963267948966, 1.5707963267948966)
    p = u
    a = u
    for k in range(1, 11):
        p = -p * u * u / (2 * k * (2 * k + 1))
        a = a + p
    return a

def _split(z):
    parts = [z.reshape(15, 12, 8, 4, 2)]
    for j in range(1, 4):
        low = [p.mean(axis=j, keepdims=True) for p in parts]
        parts = low + [p - q for p, q in zip(parts, low)]
    return parts

def _apply(a, p, t):
    return (a @ p.reshape(15, -1)).reshape(
        15, 12 if t % 2 else 1, 8 if (t // 2) % 2 else 1,
        4 if t // 4 else 1, 2)

def _inverse(a):
    f = la.cho_factor(a.T, lower=True, overwrite_a=True, check_finite=False)
    return la.cho_solve(f, np.eye(len(a)).T, overwrite_b=True,
                        check_finite=False)

def _prior(df):
    p = np.arange(15)
    h = p // 3
    o = p % 3
    same = (h[:, None] == h[None, :]) * 1.0
    boron = (o[:, None] == o[None, :]) - 1.0 / 3.0
    f = (h[:, None] > 0) * (h[None, :] > 0)
    r = (h[:, None] == 0) * (h[None, :] == 0)
    a = np.ones((15, 15)) / 15.0
    b = same / 3.0 - a
    c = boron * f / 4.0
    d = boron * r
    e = np.eye(15) - a - b - c - d
    projectors = (a, b, c, d, e)
    v = ((500., 160., 95., 28.), (95., 60., 30., 12.),
         (9., 8., 8., 2.), (10., 4., 3., 1.5),
         (24., 28., 16., 6.), (35., 20., 12., 5.),
         (8., 5., 4., 2.), (6., 3., 2., 0.))
    matrices = []
    for t, (u, x, y, z) in enumerate(v):
        m = 15.0 * u * a + 3.75 * x * b + 6.0 * y * c
        m += 1.5 * (0.6 * y + z) * d + 2.0 * z * e
        matrices.append(m * (384.0 / df[t]))
    return np.array(matrices), projectors

def _missing(inv, mask, bounds, table):
    v = np.zeros((8, 15, 15))
    for i in range(15):
        a = slice(bounds[i], bounds[i + 1])
        for j in range(i + 1):
            b = slice(bounds[j], bounds[j + 1])
            x = inv[a, b]
            m = mask[a, b]
            r = np.array([x[m == k].sum() for k in range(8)]) @ table
            v[:, i, j] = r
            v[:, j, i] = r
    return v

def _modes(parts, cov, noise, df, weights):
    dims = (12, 8, 4)
    ii = np.arange(15)
    latent = []
    reliability = []
    for t in range(8):
        a = cov[t] @ _inverse(cov[t] + np.eye(15) * noise)
        latent.append(_apply(a, parts[t], t))
        reliability.append(max(0.0, a[ii, ii].mean()))
    result = []
    for j, k in enumerate(dims):
        prior = (np.eye(k) - 1.0 / k) * (k / (k - 1.0))
        g = np.zeros((k, k))
        total = 0.0
        for t in range(1, 8):
            if (t // (2 ** j)) % 2:
                left = 15
                for q in range(j):
                    if (t // (2 ** q)) % 2:
                        left *= dims[q]
                p = latent[t]
                p = p - 0.72 * p.mean(axis=0, keepdims=True)
                x = (p * np.sqrt(weights)).reshape(left, k, -1)
                x = np.array([x[:, i, :].reshape(-1) for i in range(k)])
                w = (df[t] / (k - 1)) ** 0.38 * reliability[t] ** 0.85
                g += w * k * (x @ x.T) / max(1.e-12, (x * x).sum())
                total += w
        result.append(0.36 * prior + 0.64 * g / max(1.e-12, total))
    return tuple(result)

def _structure(ids, targets, weights):
    grid = np.zeros((5760, 2))
    grid[ids] = targets
    given = _split(grid)
    absent = np.ones(5760, dtype=bool)
    absent[ids] = False
    holes = np.arange(5760)[absent]
    pairs = holes // 384
    bounds = [0]
    for i in range(15):
        bounds.append(bounds[-1] + int((pairs == i).sum()))
    mask = np.zeros((len(holes), len(holes)), dtype=np.int64)
    table = np.ones((8, 8)) / 384.0
    for j, k in enumerate((12, 8, 4)):
        u = (holes // (32, 4, 1)[j]) % k
        mask += (2 ** j) * (u[:, None] == u[None, :])
        b = (np.arange(8) // (2 ** j)) % 2
        table *= 1.0 + b[None, :] * (k * b[:, None] - 2.0)
    df = table[7] * 384.0
    prior, projectors = _prior(df)
    cov = prior.copy()
    noise = np.ones(15) * 47.0
    ii = np.arange(15)
    counts = (1, 12, 8, 96, 4, 48, 32, 384)
    freedom = (0.0, 0.77, 0.73, 0.79, 0.67, 0.82, 0.76, 0.62)
    for step in range(5):
        prec = np.array([_inverse(c + np.eye(15) * noise) for c in cov])
        if len(holes):
            q = (table @ prec.reshape(8, -1)).reshape(8, 15, 15)
            inv = _inverse(q[mask, pairs[:, None], pairs[None, :]])
            rhs = sum(_apply(prec[t], given[t], t) for t in range(8))
            grid[holes] = -(inv @ rhs.reshape(5760, 2)[holes])
            missing = _missing(inv, mask, bounds, table)
            inv = ()
        else:
            missing = np.zeros((8, 15, 15))
        parts = _split(grid)
        change = np.zeros(15)
        updated = cov.copy()
        for t in range(8):
            x = (parts[t] * np.sqrt(weights)).reshape(15, -1)
            m = ((x @ x.T) * (384.0 / counts[t]) + missing[t]) / df[t]
            delta = prec[t] @ m @ prec[t] - prec[t]
            change += df[t] * delta[ii, ii] / 384.0
            if t:
                a = cov[t] + cov[t] @ delta @ cov[t]
                a = 0.5 * (a + a.T)
                pooled = sum(p * ((p * a).sum() / d)
                             for p, d in zip(projectors, (1, 4, 2, 2, 6)))
                u = freedom[t]
                updated[t] = 0.97 * (u * a + (1.0 - u) * pooled) + 0.03 * prior[t]
        noise = np.clip(noise + noise * noise * change, 3.0, 750.0)
        noise = 0.98 * noise + 0.02 * noise.mean()
        cov = updated
    modes = _modes(parts, cov, noise, df, weights)
    cov *= df[:, None, None] / 384.0
    return cov, modes, noise

def _tables(cov, modes):
    u = np.arange(480)
    p = u // 32
    b = (u // 4) % 8
    s = u % 4
    kb = modes[1][b[:, None], b[None, :]]
    ks = modes[2][s[:, None], s[None, :]]
    z = np.zeros((2, 480, 480))
    for t in range(8):
        r = cov[t][p[:, None], p[None, :]]
        if (t // 2) % 2:
            r *= kb
        if t // 4:
            r *= ks
        z[t % 2] += r
    return z

def _kernel(x, train, tab, ligand):
    a = x[:, 0, None]
    b = train[None, :, 0]
    r = tab[1, a, b]
    r *= ligand[x[:, 1, None], train[None, :, 1]]
    r += tab[0, a, b]
    return r

def _factor(train, tab, ligand, nugget):
    n = len(train)
    a = np.zeros((n, n)).T
    for i in range(0, n, 192):
        a[:, i:i + 192] = _kernel(train[i:i + 192], train, tab, ligand).T
    j = np.arange(n)
    a[j, j] += nugget
    return la.cho_factor(a, lower=True, overwrite_a=True, check_finite=False)

def _residuals(train, tab, ligand, noise, targets):
    f = _factor(train, tab, ligand, noise)
    coef = la.cho_solve(f, targets, check_finite=False)
    t = la.solve_triangular(f[0], np.eye(len(train)).T, lower=True,
                            overwrite_b=True, check_finite=False)
    t *= t
    return coef, t.sum(axis=0)

def _variances(train, targets, coef, diag, weights, scale, center, noise):
    c = train[:, 0]
    p = c // 32
    l = train[:, 1]
    b = (c // 4) % 8
    s = c % 4
    mu = (targets[:, 1] - coef[:, 1] / diag) * scale[1] + center[1]
    region = np.clip(mu / 10.0, 0.0, 9.0).astype(np.int64)
    err = ((coef * coef) @ weights) / diag
    clipped = np.minimum(err, 9.0)
    avg = max(1.e-6, clipped.mean())
    profile = np.ones(len(c)) * avg
    groups = (p, region, l, b, s, l * 4 + s, b * 4 + s, p * 4 + s,
              (p // 3) * 12 + l)
    for j, g in enumerate(groups):
        pseudo = 45.0 if j < 5 else 78.0
        scaled = clipped / profile
        ratio = np.zeros(int(g.max()) + 1)
        for i in range(len(ratio)):
            use = g == i
            ratio[i] = (scaled[use].sum() + pseudo) / (use.sum() + pseudo)
        profile *= ratio[g]
    nugget = noise[p] * np.clip(profile / avg, 0.30, 3.5) ** 0.9
    unusual = np.maximum(err / np.maximum(profile, 0.08) - 9.0, 0.0)
    nugget *= np.minimum(1.0 + 0.1 * unusual, 7.0)
    v = np.minimum(coef[:, 0] ** 2 / diag, 10.0) / diag
    variance = np.zeros(15)
    for i in range(15):
        use = p == i
        variance[i] = (v[use].sum() + 18.0 * v.mean()) / (use.sum() + 18.0)
    correction = np.exp(-variance * scale[0] ** 2 / (2.0 * 53.0 ** 2))
    return nugget, correction

def fit(X, y):
    train, ids = _codes(X)
    targets = np.array([_transform(y), y]).T.copy()
    center = targets.mean(axis=0)
    scale = np.maximum(targets.std(axis=0) / 28.0, 1.e-7)
    targets = (targets - center) / scale
    weights = np.array([0.65, 0.35])
    cov, modes, noise = _structure(ids, targets, weights)
    tab = _tables(cov, modes)
    coef, diag = _residuals(train, tab, modes[0], noise[train[:, 0] // 32], targets)
    nugget, correction = _variances(train, targets, coef, diag, weights,
                                     scale, center, noise)
    f = _factor(train, tab, modes[0], nugget)
    alpha = la.cho_solve(f, targets, check_finite=False)
    learned = (cov, modes, alpha, center, scale, correction)
    return learned, (), (train,)

def predict(state, X):
    learned, buffers, examples = state
    cov, modes, alpha, center, scale, correction = learned
    train = examples[0]
    tab = _tables(cov, modes)
    query, ids = _codes(X)
    out = np.zeros(len(query))
    for i in range(0, len(query), 192):
        x = query[i:i + 192]
        k = _kernel(x, train, tab, modes[0])
        mu = (k @ alpha) * scale + center
        curved = 52.0 + 53.0 * correction[x[:, 0] // 32] * _reverse(mu[:, 0])
        out[i:i + 192] = 0.65 * curved + 0.35 * mu[:, 1]
    return np.clip(out, 0.0, 100.0)
