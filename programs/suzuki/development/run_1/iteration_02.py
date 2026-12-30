def _codes(X):
    a = X[:, 0]
    b = X[:, 1]
    h = np.maximum(a - 2, 0)
    o = np.where(a < 3, a, np.where(b == 3, 0, b + 1))
    l = X[:, 2]
    t = X[:, 3]
    s = X[:, 4]
    p = h * 3 + o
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
    parts = [z.reshape(5, 3, 12, 8, 4, 2)]
    for j in range(5):
        low = [p.mean(axis=j, keepdims=True) for p in parts]
        parts = low + [p - q for p, q in zip(parts, low)]
    return parts

def _inverse(a):
    f = la.cho_factor(a.T, lower=True, overwrite_a=True, check_finite=False)
    return la.cho_solve(f, np.eye(len(a)).T, overwrite_b=True,
                        check_finite=False)

def _profiles(parts, df, reliability, weights):
    dims = (5, 3, 12, 8, 4)
    out = []
    for j, k in enumerate(dims):
        prior = (np.eye(k) - 1.0 / k) * (k / (k - 1.0))
        g = np.zeros((k, k))
        total = 0.0
        for i, p in enumerate(parts):
            if (i // (2 ** j)) % 2:
                left = 1
                for t in range(j):
                    if (i // (2 ** t)) % 2:
                        left *= dims[t]
                x = (p * np.sqrt(weights)).reshape(left, k, -1)
                x = np.array([x[:, t, :].reshape(-1) for t in range(k)])
                r = x @ x.T
                w = (df[i] / (k - 1)) ** 0.37 * reliability[i] ** 1.15
                g += w * k * r / max(1.e-12, (x * x).sum())
                total += w
        out.append(0.32 * prior + 0.68 * g / max(total, 1.e-12))
    return tuple(out)

def _structure(ids, y, weights):
    dims = (5, 3, 12, 8, 4)
    strides = (1152, 384, 32, 4, 1)
    size = 5760
    grid = np.zeros((size, 2))
    grid[ids] = y
    given = _split(grid)
    absent = np.ones(size, dtype=bool)
    absent[ids] = False
    holes = np.arange(size)[absent]
    m = len(holes)
    mask = np.zeros((m, m), dtype=np.int64)
    idx = np.arange(32)
    table = np.ones((32, 32)) / size
    for j, k in enumerate(dims):
        u = (holes // strides[j]) % k
        mask += (2 ** j) * (u[:, None] == u[None, :])
        b = (idx // (2 ** j)) % 2
        table *= 1.0 + b[None, :] * (k * b[:, None] - 2)
    df = table[31] * size
    v = np.array([1000., 160., 95., 20., 95., 60., 30., 12.,
                  9., 8., 8., 2., 10., 4., 3., 1.5,
                  24., 28., 16., 6., 35., 20., 12., 5.,
                  8., 5., 4., 2., 6., 4., 3., 0.])
    noise = 45.0
    for step in range(4):
        lam = noise + size * v / df
        if m:
            precision = table @ (1.0 / lam)
            inv = _inverse(precision[mask])
            rhs = sum(p / a for p, a in zip(given, lam))
            grid[holes] = -(inv @ rhs.reshape(size, 2)[holes])
            tr = np.array([inv.T[mask == j].sum() for j in range(32)])
            info = np.clip(1.0 - (tr @ table) / (df * lam), 1.e-8, 1.0)
            inv = ()
        else:
            info = np.ones(32)
        parts = _split(grid)
        energy = np.array([(p.reshape(-1, 2) ** 2).mean(axis=0) @ weights
                           for p in parts])
        score = energy * size / (df * lam)
        reliability = info * (1.0 - noise / lam)
        r = df / lam
        noise = max(0.5, noise * (score @ r) / max(info @ r, 1.e-12))
        stabilizer = 0.6 / df
        ratio = (score + stabilizer) / (info + stabilizer)
        v[1:] *= np.clip(ratio[1:], 0.15, 5.0)
    cov = _profiles(parts, df, reliability, weights)
    return v, cov, noise

def _tables(v, cov):
    u = np.arange(480)
    axes = (u // 96, (u // 32) % 3, (u // 4) % 8, u % 4)
    products = [np.ones((480, 480))]
    for a, j in zip(axes, (0, 1, 3, 4)):
        w = cov[j][a[:, None], a[None, :]]
        products = products + [p * w for p in products]
    z = np.zeros((2, 480, 480))
    for i, p in enumerate(products):
        j = i % 4 + 8 * (i // 4)
        z[0] += v[j] * p
        z[1] += v[j + 4] * p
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
    l = train[:, 1]
    h = c // 96
    o = (c // 32) % 3
    b = (c // 4) % 8
    s = c % 4
    mu = (targets[:, 1] - coef[:, 1] / diag) * scale[1] + center[1]
    region = np.clip(mu / 10.0, 0.0, 9.0).astype(np.int64)
    err = ((coef * coef) @ weights) / diag
    clipped = np.minimum(err, 8.0)
    avg = max(1.e-6, clipped.mean())
    profile = np.ones(len(c)) * avg
    groups = (region, h, o, l, b, s, c // 32, l * 4 + s, b * 4 + s,
              (c // 32) * 4 + s, h * 12 + l)
    for j, g in enumerate(groups):
        pseudo = 42.0 if j < 6 else 75.0
        scaled = clipped / profile
        ratio = np.zeros(int(g.max()) + 1)
        for i in range(len(ratio)):
            use = g == i
            ratio[i] = (scaled[use].sum() + pseudo) / (use.sum() + pseudo)
        profile *= ratio[g]
    nugget = noise * np.clip(profile / avg, 0.28, 3.2) ** 0.9
    unusual = np.maximum(err / np.maximum(profile, 0.08) - 7.0, 0.0)
    nugget *= np.minimum(1.0 + 0.16 * unusual, 10.0)
    variance = np.mean(np.minimum(coef[:, 0] ** 2 / diag, 9.0) / diag)
    correction = np.exp(-0.9 * variance * scale[0] ** 2 / (2.0 * 53.0 ** 2))
    return nugget, correction

def fit(X, y):
    train, ids = _codes(X)
    targets = np.array([_transform(y), y]).T.copy()
    center = targets.mean(axis=0)
    scale = np.maximum(targets.std(axis=0) / 28.0, 1.e-7)
    targets = (targets - center) / scale
    weights = np.array([0.72, 0.28])
    v, cov, noise = _structure(ids, targets, weights)
    tab = _tables(v, cov)
    coef, diag = _residuals(train, tab, cov[2], noise, targets)
    nugget, correction = _variances(train, targets, coef, diag, weights,
                                     scale, center, noise)
    f = _factor(train, tab, cov[2], nugget)
    alpha = la.cho_solve(f, targets, check_finite=False)
    learned = (v, cov, alpha, center, scale, correction)
    return learned, (), (train,)

def predict(state, X):
    learned, buffers, examples = state
    v, cov, alpha, center, scale, correction = learned
    train = examples[0]
    tab = _tables(v, cov)
    query, ids = _codes(X)
    out = np.zeros(len(query))
    for i in range(0, len(query), 192):
        k = _kernel(query[i:i + 192], train, tab, cov[2])
        mu = (k @ alpha) * scale + center
        curved = 52.0 + 53.0 * correction * _reverse(mu[:, 0])
        out[i:i + 192] = 0.72 * curved + 0.28 * mu[:, 1]
    return np.clip(out, 0.0, 100.0)
