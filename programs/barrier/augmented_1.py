import numpy as np

def _center(values):
    a = np.asarray(values, dtype=np.float64)
    return a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()

def _mirror_scale(x):
    a = 0.0064 + 0.9936 * (x[:, 0] == x[:, 1])
    b = 0.0064 + 0.9936 * (x[:, 2] == x[:, 3])
    return 1.0 / np.sqrt(1.0 + 0.58 * a * b)

def _kernel(x, z):
    side = _center([
        [1.00, 0.00, 0.10, 0.08, 0.00],
        [0.00, 1.30, 0.40, 0.00, 0.00],
        [0.10, 0.40, 0.90, 0.00, 0.00],
        [0.08, 0.00, 0.00, 1.00, 0.14],
        [0.00, 0.00, 0.00, 0.14, 1.55]
    ])
    leaving = _center([
        [1.00, 0.00, 0.00],
        [0.00, 1.00, 0.82],
        [0.00, 0.82, 1.00]
    ])
    incoming = _center([
        [1.15, 0.25, 0.00, 0.00],
        [0.25, 1.05, 0.00, 0.00],
        [0.00, 0.00, 1.00, 0.80],
        [0.00, 0.00, 0.80, 1.00]
    ])

    l = leaving[x[:, 4, None], z[None, :, 4]]
    n = incoming[x[:, 5, None], z[None, :, 5]]
    ln = l * n
    k = 100.0 + 110.0 * l + 160.0 * n + 35.0 * ln

    a = side[x[:, 0, None], z[None, :, 0]]
    b = side[x[:, 0, None], z[None, :, 1]]
    c = side[x[:, 1, None], z[None, :, 0]]
    d = side[x[:, 1, None], z[None, :, 1]]
    sa = (a + d) + (b + c)
    da = (a + d) - (b + c)
    aa = a * d + 0.78 * b * c
    del a, b, c, d

    a = side[x[:, 2, None], z[None, :, 2]]
    b = side[x[:, 2, None], z[None, :, 3]]
    c = side[x[:, 3, None], z[None, :, 2]]
    d = side[x[:, 3, None], z[None, :, 3]]
    sb = (a + d) + (b + c)
    db = (a + d) - (b + c)
    bb = a * d + 0.64 * b * c
    del a, b, c, d

    k += sa * (13.0 + 1.85 * n + 0.95 * l + 0.36 * ln)
    k += da * (1.15 + 0.26 * n + 0.14 * l + 0.07 * ln)
    k += sb * (8.0 + 1.35 * n + 0.52 * l + 0.26 * ln)
    k += db * (1.6 + 0.43 * n + 0.16 * l + 0.09 * ln)
    k += aa * (3.6 + 1.05 * n + 0.50 * l + 0.16 * ln)
    k += bb * (1.9 + 0.73 * n + 0.29 * l + 0.12 * ln)
    cross = (0.46 * sa * sb + 0.15 * sa * db
             + 0.11 * da * sb + 0.23 * da * db)
    k += cross * (1.0 + 0.38 * n + 0.19 * l + 0.07 * ln)
    k += (aa * (0.15 * sb + 0.07 * db)
          + bb * (0.12 * sa + 0.05 * da)) * (1.0 + 0.30 * n)
    k += 0.12 * aa * bb
    del sa, da, sb, db, aa, bb, cross, n, l, ln

    local_ion = np.array([
        [0.30, 0.60, 0.34, 0.34],
        [0.60, 4.45, 0.95, 0.95],
        [0.34, 0.95, 2.35, 2.16],
        [0.34, 0.95, 2.16, 2.45]
    ])
    local = np.ones_like(k)
    mirror = np.ones_like(k)
    for j in range(4):
        local *= 1.08 * (x[:, j, None] == z[None, :, j]) - 0.08
        mirror *= 1.08 * (x[:, j, None] == z[None, :, j ^ 1]) - 0.08
    local += 0.58 * mirror
    local *= _mirror_scale(x)[:, None]
    local *= _mirror_scale(z)[None, :]
    k += local * local_ion[x[:, 5, None], z[None, :, 5]]
    return k

def fit(X, y):
    x = np.array(X, dtype=np.int64, copy=True)
    target = np.asarray(y, dtype=np.float64) - 25.0
    size = len(x)
    k = _kernel(x, x)
    diag = np.diag_indices(size)
    base = k[diag].copy()
    ion = x[:, 5]
    noise = np.array([1.22, 0.57, 0.29, 0.29])[ion]
    width = np.array([0.75, 0.61, 0.37, 0.37])[ion]
    penalty = noise.copy()
    for i in range(10):
        k[diag] = base + penalty
        coef = np.linalg.solve(k, target)
        residual = penalty * coef
        penalty = noise * np.sqrt(1.0 + (residual / width) ** 2)
    return (x, coef), size, size

def predict(state, X):
    z, coef = state
    x = np.asarray(X, dtype=np.int64)
    out = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 512):
        stop = min(start + 512, len(x))
        out[start:stop] = 25.0 + _kernel(x[start:stop], z) @ coef
    return out
