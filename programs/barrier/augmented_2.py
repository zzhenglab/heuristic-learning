import numpy as np

def _contacts(x):
    r = x[:, :4]
    donors = np.sum(r == 4, axis=1)
    nitro = np.any(r == 1, axis=1)
    alpha_full = np.all(r[:, :2] != 0, axis=1)
    beta_full = np.all(r[:, 2:] != 0, axis=1)
    beta_methyl = np.any(r[:, 2:] == 3, axis=1)
    hydrogen = np.column_stack((
        1.25 * ((donors > 0) - 0.55),
        (donors > 1) - 0.18,
        0.65 * ((donors > 2) - 0.04),
        0.85 * (((donors > 0) & nitro) - 0.20)))
    crowded = np.column_stack((
        (alpha_full & beta_full) - 0.35,
        (alpha_full & beta_methyl) - 0.20))
    return hydrogen, crowded

def _contrasts(k):
    j = np.arange(1, k)
    i = np.arange(k)[:, None]
    return ((i < j).astype(float) - j * (i == j)) / np.sqrt(j * (j + 1))

def _cross(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)

def _scale_features(x):
    r = _contrasts(5)[x[:, :4]]
    a = (r[:, 0] + r[:, 1]) * 0.7071067811865476
    b = (r[:, 2] + r[:, 3]) * 0.7071067811865476
    d = (r[:, 0] - r[:, 1]) * 0.44
    e = (r[:, 2] - r[:, 3]) * 0.44
    sites = np.hstack((a, b, d, e))
    lc = _contrasts(3)
    nc = _contrasts(4)
    lc[1:] = 0.70 * lc[1:] + 0.30 * np.mean(lc[1:], axis=0)
    nc[2:] = 0.65 * nc[2:] + 0.35 * np.mean(nc[2:], axis=0)
    l = lc[x[:, 4]]
    n = nc[x[:, 5]]
    return np.hstack((sites, 0.70 * l, 0.70 * n,
                      0.58 * _cross(sites, n),
                      0.38 * _cross(sites, l),
                      0.72 * _cross(l, n),
                      0.46 * _cross(a, b)))

def _scales(x, weights, offset):
    return np.exp(np.clip(_scale_features(x) @ weights + offset, -0.42, 0.48))

def _pairs(cov, x, z, pos):
    i = np.arange(25) // 5
    j = np.arange(25) % 5
    c00 = cov[i[:, None], i]
    c01 = cov[i[:, None], j]
    c10 = cov[j[:, None], i]
    c11 = cov[j[:, None], j]
    ix = (5 * x[:, pos] + x[:, pos + 1])[:, None]
    iz = 5 * z[:, pos] + z[:, pos + 1]
    total = (c00 + c11) + (c01 + c10)
    contrast = (c00 + c11) - (c01 + c10)
    pair = c00 * c11 + c01 * c10
    oriented = c00 * c11 - c01 * c10
    direct = (0.47 + 0.53 * c00) * (0.47 + 0.53 * c11)
    mirror = (0.47 + 0.53 * c01) * (0.47 + 0.53 * c10)
    return (total[ix, iz], contrast[ix, iz], pair[ix, iz],
            oriented[ix, iz], direct[ix, iz], mirror[ix, iz])

def _roles(t, u):
    lv = np.array([1.33, -0.52, -0.81])
    lc = np.outer(lv, lv) + 0.085 * (np.eye(3) - 1.0 / 3.0)
    nv = np.array([-1.03, -0.89, 0.895, 1.025])
    nw = np.array([0.80, -1.20, 0.20, 0.20])
    nc = 0.70 * np.outer(nv, nv) + 0.58 * np.outer(nw, nw)
    nc += 0.095 * (np.eye(4) - 0.25)
    return lc[(t // 4)[:, None], u // 4], nc[(t % 4)[:, None], u % 4]

def _couplings():
    t = np.arange(12)
    L, N = _roles(t, t)
    LN = L * N
    main = np.array((
        1.90 + 0.44 * N + 0.21 * L + 0.042 * LN,
        0.88 + 0.25 * N + 0.12 * L + 0.026 * LN,
        0.765 + 0.195 * N + 0.095 * L + 0.029 * LN,
        0.205 + 0.062 * N + 0.031 * L,
        0.060 + 0.020 * N + 0.010 * L,
        0.105 + 0.036 * N + 0.020 * L,
        0.090 + 0.035 * N + 0.020 * L,
        12.0 + 2.55 * N + 1.35 * L + 0.33 * LN,
        8.0 + 1.70 * N + 0.82 * L + 0.23 * LN,
        0.50 + 0.20 * N + 0.11 * L + 0.032 * LN,
        0.74 + 0.28 * N + 0.13 * L + 0.042 * LN,
        0.133 + 0.045 * N + 0.023 * L,
        0.115 + 0.041 * N + 0.020 * L,
        0.075 + 0.032 * N + 0.016 * L))
    local = np.array([
        [1.75, 1.34, 0.79, 0.74],
        [1.34, 4.95, 0.99, 0.92],
        [0.79, 0.99, 2.12, 2.055],
        [0.74, 0.92, 2.055, 2.24]])
    ff = np.zeros((4, 4))
    ff[1, 1] = 1.0
    n = N[:4, :4]
    fine = np.array((local,
                     0.037 + 0.012 * n + 0.108 * ff,
                     0.025 + 0.009 * n + 0.074 * ff,
                     0.006 + 0.026 * ff))
    return main, fine

def _add(gram, terms, couplings, t, u):
    for k in range(len(terms)):
        gram += terms[k] * couplings[k][t[:, None], u]

def _moments(terms, couplings, anchor, ranks, t, precision, location):
    result = np.empty_like(couplings)
    for k in range(len(terms)):
        c = couplings[k]
        loading = c[t]
        means = loading * location[:, None]
        second = means.T @ (terms[k] @ means)
        conditional = ranks[k] * c - loading.T @ ((terms[k] * precision) @ loading)
        strength = 4.0 + 16.0 / ranks[k]
        moment = (strength * anchor[k] + conditional + second) / (strength + ranks[k])
        result[k] = 0.5 * (moment + moment.T)
    return result

def _pack(c):
    i, j = np.triu_indices(c.shape[1])
    return c[:, i, j].copy()

def _unpack(packed, k):
    i, j = np.triu_indices(k)
    c = np.empty((len(packed), k, k))
    c[:, i, j] = packed
    c[:, j, i] = packed
    return c

def _kernel(x, z):
    center = np.eye(5) - 0.2
    cov = (center * np.array([0.65, 1.18, 0.78, 0.92, 1.42])) @ center
    electronic = np.array([0.0, -1.1, -0.9, 0.8, 1.2])
    bulk = np.array([-1.3, 0.7, -0.4, 0.7, 0.3])
    polar = np.array([-1.0, 0.67, 0.67, -1.01, 0.67])
    cov += 0.23 * np.outer(electronic, electronic)
    cov += 0.14 * np.outer(bulk, bulk)
    beta = 0.91 * cov + 0.16 * np.outer(polar, polar)

    close = np.array([
        [0.18, 0.00, 0.00, 0.00],
        [0.00, 14.75, 0.00, 0.00],
        [0.00, 0.00, 0.72, 0.675],
        [0.00, 0.00, 0.675, 0.72]])
    fv = np.array([-0.46, 1.18, -0.30, -0.42])
    ions = (x[:, 5, None], z[:, 5])
    L, N = _roles(4 * x[:, 4] + x[:, 5], 4 * z[:, 4] + z[:, 5])
    K = 900.0 + 105.0 * L + 165.0 * N + 17.0 * L * N

    hx, sx = _contacts(x)
    hz, sz = _contacts(z)
    F = fv[x[:, 5, None]] * fv[z[:, 5]]
    K += (hx @ hz.T) * (1.60 + 0.44 * L + 0.52 * N + 1.65 * F)
    K += (sx @ sz.T) * (1.15 + 0.48 * N + 0.24 * L)
    del F, N

    FF = (x[:, 5, None] == 1) & (z[:, 5] == 1)
    H = close[ions]
    for j in range(4):
        mismatch = 0.21 - (0.12 if j < 2 else 0.09) * FF
        H *= mismatch + (1.0 - mismatch) * (x[:, j, None] == z[:, j])
    del mismatch

    A, D, P, U, T, V = _pairs(cov, x, z, 0)
    B, E, Q, W, S, R = _pairs(beta, x, z, 2)
    local = T * S + 0.26 * V * R
    del T, S, V, R
    G = local * L * (0.26 + 0.32 * FF)
    del L, FF
    terms = (P, Q, A * B, D * E, A * E + D * B, U, W,
             A, B, D, E, P * B, Q * A, P * Q)
    detail = (local, U * E + W * D, P * E + Q * D, U * B + W * A)
    return K, G, H, terms, detail

def fit(X, y):
    rows = X.copy()
    gram, fine, near, terms, detail = _kernel(rows, rows)
    n = len(y)
    diag = np.diag_indices(n)
    donors = np.sum(X[:, :4] == 4, axis=1)
    nitro = np.sum(X[:, :4] == 1, axis=1)
    ion = X[:, 5]
    tasks = 4 * X[:, 4] + ion
    sigma = (np.array([1.54, 1.69, 1.65, 1.55])[ion]
             + 0.115 * nitro + 0.21 * donors
             + 0.15 * donors * (ion == 1)
             + 0.115 * (X[:, 4] == 0))

    initial, local = _couplings()
    main, extra = initial, local
    ranks = (10, 10, 16, 16, 32, 6, 6, 4, 4, 4, 4, 40, 40, 100)
    for iteration in range(2):
        prior = gram + fine + near
        _add(prior, terms, main, tasks, tasks)
        _add(prior, detail, extra, ion, ion)
        prior[diag] += sigma * sigma
        precision = np.linalg.inv(prior)
        del prior
        alpha = precision @ y
        rootdiag = np.sqrt(np.diag(precision))
        spread = np.abs(alpha) / rootdiag
        location = np.clip(alpha, -2.6 * rootdiag, 2.6 * rootdiag)
        main = _moments(terms, main, initial, ranks, tasks, precision, location)
        extra = _moments(detail, extra, local, (625, 48, 80, 48),
                         ion, precision, location)
        del precision
    _add(gram, terms, main, tasks, tasks)
    _add(fine, detail, extra, ion, ion)
    del terms, detail
    packed = _pack(main)
    small = _pack(extra)

    spread = np.minimum(spread / (np.mean(spread) + 1e-12), 3.0)
    spread -= np.mean(spread)
    features = _scale_features(rows)
    center = np.mean(features, axis=0)
    features -= center
    m = features.shape[1]
    weights = np.linalg.solve(features.T @ features + 64.0 * np.eye(m),
                              features.T @ spread)
    offset = -float(center @ weights)
    scale = _scales(rows, weights, offset)
    root = np.sqrt(scale)
    narrow = np.where(ion == 1, scale, root)
    gram += fine * np.outer(root, root) + near * np.outer(narrow, narrow)
    del fine, near
    sigma *= scale
    base = sigma * sigma
    delta = sigma * (0.81 - 0.065 * (ion == 1))
    penalty = base
    old = np.zeros(n)
    for step in range(5):
        gram[diag] += penalty - old
        coef = np.linalg.solve(gram, y)
        if step < 4:
            residual = penalty * coef
            old = penalty
            penalty = base * np.sqrt(1.0 + (residual / delta) ** 2)
    state = (rows, coef, weights, offset, packed, small)
    return state, int(n + m + 1 + packed.size + small.size), n

def predict(state, X):
    rows, coef, weights, offset, packed, small = state
    main = _unpack(packed, 12)
    extra = _unpack(small, 4)
    result = np.empty(len(X), dtype=np.float64)
    reference = _scales(rows, weights, offset)
    refroot = np.sqrt(reference)
    refnear = np.where(rows[:, 5] == 1, reference, refroot)
    u = 4 * rows[:, 4] + rows[:, 5]
    for start in range(0, len(X), 256):
        stop = min(start + 256, len(X))
        query = X[start:stop]
        gram, fine, near, terms, detail = _kernel(query, rows)
        t = 4 * query[:, 4] + query[:, 5]
        _add(gram, terms, main, t, u)
        _add(fine, detail, extra, query[:, 5], rows[:, 5])
        scale = _scales(query, weights, offset)
        root = np.sqrt(scale)
        narrow = np.where(query[:, 5] == 1, scale, root)
        gram += fine * np.outer(root, refroot) + near * np.outer(narrow, refnear)
        result[start:stop] = gram @ coef
    return result
