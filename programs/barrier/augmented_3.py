import numpy as np

def _pair(x, z, i, g):
    j = i + 1
    a = g[x[:, i, None], z[None, :, i]]
    b = g[x[:, j, None], z[None, :, j]]
    c = g[x[:, i, None], z[None, :, j]]
    d = g[x[:, j, None], z[None, :, i]]
    direct = a + b
    reverse = c + d
    p = a * b
    q = c * d
    return direct + reverse, direct - reverse, 0.5 * (p + q), 0.5 * (p - q)

def _local(x, z, g):
    p = 0.095 * g + 1.22 * np.eye(5) + 0.064
    direct = p[x[:, 0, None], z[None, :, 0]]
    reverse = p[x[:, 0, None], z[None, :, 1]]
    mirror = (1, 0, 3, 2)
    for i in range(1, 4):
        direct *= p[x[:, i, None], z[None, :, i]]
        reverse *= p[x[:, i, None], z[None, :, mirror[i]]]
    return direct + 0.68 * reverse

def _kernel(x, z):
    electronic = np.array([0.1, -1.2, -1.0, 0.75, 1.35])
    bulk = np.array([-1.65, 0.75, -0.6, 1.0, 0.5])
    g = 0.72 * (np.eye(5) - 0.2)
    g += 0.21 * np.outer(electronic, electronic)
    g += 0.12 * np.outer(bulk, bulk)

    lv = np.array([1.0, -0.5, -0.5])
    lw = np.array([0.0, 0.5, -0.5])
    lg = 1.4 * np.outer(lv, lv) + 0.55 * np.outer(lw, lw)
    nv = np.array([-0.95, -0.65, 0.8, 0.8])
    nw = np.array([0.85, -0.85, 0.0, 0.0])
    nt = np.array([0.0, 0.0, 0.42, -0.42])
    nu = np.outer(nv, nv) + np.outer(nw, nw) + np.outer(nt, nt)
    sensitivity = np.array([0.96, 1.15, 0.91, 1.32])
    shared = np.outer(sensitivity, sensitivity)
    high = shared.copy()
    high[1, 1] += 4.15
    coupling = np.array([0.98, 1.15, 0.73, 1.05])
    mixed = np.outer(coupling, coupling)
    mixed[1, 1] += 0.50
    heavy = np.array([0.0, 0.0, 1.0, 1.0])
    local = 0.046 * shared + 0.24 * np.outer(heavy, heavy)
    local[1, 1] += 2.65
    specific = nu * high
    specific[1, 1] += 1.40

    l = lg[x[:, 4, None], z[None, :, 4]]
    n = nu[x[:, 5, None], z[None, :, 5]]
    h = high[x[:, 5, None], z[None, :, 5]]
    nh = specific[x[:, 5, None], z[None, :, 5]]
    mh = mixed[x[:, 5, None], z[None, :, 5]]
    lh = l * mh
    k = 65.0 * l + 110.0 * n + 10.0 * l * n
    k += local[x[:, 5, None], z[None, :, 5]] * _local(x, z, g)
    ln = l * n * (0.5 + 0.5 * mh)

    a, da, aa, qa = _pair(x, z, 0, g)
    k += a * (12.0 + 1.90 * l + 3.60 * n + 0.32 * ln)
    k += da * (1.65 + 0.34 * l + 0.78 * n + 0.075 * ln)
    k += aa * (3.60 + 0.19 * lh + 0.36 * nh)
    k += qa * (1.25 + 0.075 * lh + 0.14 * nh)

    b, db, bb, qb = _pair(x, z, 2, g)
    k += b * (6.5 + 0.90 * l + 2.15 * n + 0.21 * ln)
    k += db * (1.95 + 0.33 * l + 0.82 * n + 0.070 * ln)
    k += bb * (2.25 + 0.12 * lh + 0.24 * nh)
    k += qb * (0.96 + 0.060 * lh + 0.105 * nh)

    k += (a * b) * (0.53 + 0.034 * lh + 0.061 * nh)
    k += (a * db + da * b) * (0.19 + 0.014 * lh + 0.026 * nh)
    k += (da * db) * (0.30 + 0.021 * lh + 0.037 * nh)
    k += 0.067 * h * ((aa + qa) * (b + db) + (bb + qb) * (a + da))
    k += 0.081 * h * (aa * b + qa * db + bb * a + qb * da)
    k += 0.055 * h * (aa + qa) * (bb + qb)
    k += 0.010 * h * (aa - qa) * (bb - qb)
    return k

def fit(X, y):
    order = np.lexsort((y, X[:, 5], X[:, 4], X[:, 3],
                        X[:, 2], X[:, 1], X[:, 0]))
    x = X[order].copy()
    t = y[order]
    m = len(t)
    k = _kernel(x, x)
    base = np.array([3.05, 3.05, 3.65, 3.50])[x[:, 5]]
    robust = np.array([0.38, 0.20, 0.23, 0.27])[x[:, 5]]
    d = base.copy()
    rhs = np.column_stack((t, np.ones(m)))
    idx = np.diag_indices(m)
    for step in range(7):
        system = k.copy()
        system[idx] += d
        sol = np.linalg.solve(system, rhs)
        intercept = np.sum(sol[:, 0]) / np.sum(sol[:, 1])
        coef = sol[:, 0] - intercept * sol[:, 1]
        if step < 6:
            residual = d * coef
            d = base + robust * residual * residual
    return (x, coef, float(intercept)), m + 1, m

def predict(state, X):
    x, coef, intercept = state
    result = np.empty(len(X), dtype=np.float64)
    for i in range(0, len(X), 256):
        block = X[i:i + 256]
        result[i:i + len(block)] = _kernel(block, x) @ coef + intercept
    return np.maximum(result, 0.0)
