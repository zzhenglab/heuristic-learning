import numpy as np

def _dot(a, b):
    return np.sum(a * b, axis=-1)

def _length(a):
    return np.sqrt(np.maximum(_dot(a, a), 1.e-24))

def _unit(a):
    return a / _length(a)[..., None]

def _angle(a, b):
    return np.arccos(np.clip(_dot(a, b), -1., 1.))

def _next(a):
    return np.roll(a, -1, axis=1)

def _sum(a):
    return np.sum(a, axis=1)

def _coords(X):
    c = X[:, :6]
    hydrogen = X[:, 6:]
    h = hydrogen - c
    b = _next(c) - c
    rh = _length(h)
    rb = _length(b)
    h = h / rh[..., None]
    b = b / rb[..., None]
    a = -np.roll(b, 1, axis=1)
    normal = _unit(np.cross(b - h, a - h))
    height = _dot(normal, h)
    s = np.sqrt(np.maximum(1. - height * height, 1.e-12))
    torsion = _dot(b, np.cross(normal, _next(normal))) / (s * _next(s))
    base = 2. * np.pi / 3.
    u = _angle(a, b) - base
    v = _angle(a, h) - base
    w = _angle(b, h) - base
    dh = rh - 1.089
    db = rb - 1.398
    g = np.stack((
        -np.expm1(-1.92 * dh) / (1.92 * .025),
        (2. * u - v - w) / .15,
        (v - w) / .14,
        3. * height / .09,
        -np.expm1(-1.85 * db) / (1.85 * .024),
        torsion / .10
    ), axis=2)
    aux = [
        45. * _sum(u * u),
        28. * _sum(v * v + w * w),
        12. * _sum(u + v + w)
    ]
    nc = _unit(np.cross(b, a))
    nh = _unit(np.cross(h, b))
    nr = _next(_unit(np.cross(a, h)))
    nn = _next(nc)
    for z in (1. - _dot(nc, nn),
              1. - _dot(nh, nr),
              2. - _dot(nh, nn) - _dot(nc, nr)):
        aux.append(7. * _sum(z))
        aux.append(14. * _sum(z * db))
        aux.append(4. * _sum(z * z))
    for x, y, k, r0, amp, both in (
        (c, c, 2, 2.42, 2., 0),
        (c, c, 3, 2.80, .5, 0),
        (hydrogen, hydrogen, 1, 2.49, .6, 0),
        (hydrogen, hydrogen, 2, 4.30, .03, 0),
        (c, hydrogen, 1, 2.16, 1.5, 1),
        (c, hydrogen, 2, 3.41, .12, 1),
        (c, hydrogen, 3, 3.89, .03, 0)
    ):
        d = _length(x - np.roll(y, -k, axis=1))
        if both:
            d = np.concatenate((d, _length(x - np.roll(y, k, axis=1))),
                               axis=1)
        delta = d - r0
        rep = np.exp(-3.3 * delta)
        aux.append(amp * _sum(rep))
        aux.append(amp * _sum(rep * delta))
    pyr = height * _next(height)
    hop = np.exp(-2.2 * db) * (_dot(normal, _next(normal)) + 3. * pyr)
    mat = np.zeros((len(X), 6, 6))
    for i in range(6):
        j = (i + 1) % 6
        mat[:, i, j] = hop[:, i]
        mat[:, j, i] = hop[:, i]
    eig = np.linalg.eigvalsh(mat)
    aux.append(25. * (2. * _sum(eig[:, :3]) + (4. / 3.) * _sum(hop)))
    z = hop - 1.
    zz = z * z
    un = _next(u)
    vn = _next(v)
    aux.append(12. * _sum(z))
    for k in range(4):
        f = np.roll(z, -k, axis=1)
        r = np.roll(z, k, axis=1)
        q = .5 * (f + r)
        aux.extend((
            8. * _sum(z * q),
            4. * _sum(zz * q),
            1.5 * _sum(zz * (f * f + r * r)),
            2. * _sum((u + un) * q),
            1.5 * _sum((w + vn) * q),
            10. * _sum(pyr * q),
            2. * _sum((u + un) * z * q)
        ))
        if k == 1 or k == 2:
            aux.append(_sum((f - r) * (u - un)))
            aux.append(.75 * _sum((f - r) * (w - vn)))
    z1 = _next(z)
    z2 = _next(z1)
    z4 = np.roll(z, 2, axis=1)
    aux.append(4. * _sum(z * z1 * z2))
    aux.append(2. * _sum(z * z1 * (_next(z2) + z4)))
    aux.append(2. * _sum(z * z2 * z4))
    return g, np.stack(aux, axis=1)

def _expand(g):
    return np.ascontiguousarray(np.stack([
        np.roll(g, -i, axis=1).transpose(2, 1, 0)
        for i in range(6)
    ]).reshape(36, 6 * len(g)))

def _pos(i):
    return 2 * (i // 6) + int(i % 6 >= 4)

def _mirror(t, j):
    b = t[j]
    m = b // 6 + int(b % 6 >= 4)
    return tuple(sorted(
        (6 * (m - a // 6 - int(a % 6 >= 4)) + a % 6) % 36
        for a in t
    ))

def _rotate(t, i):
    return tuple(sorted((a - 6 * (i // 6)) % 36 for a in t))

def _pair(i, j):
    return j * (j + 1) // 2 + i

def _front(i, j):
    return _pair(i, j) if j < 6 else 21 + 6 * (j - 6) + i

def _address(t):
    d = len(t)
    if d == 1:
        return t[0]
    if d == 2:
        return 6 + 36 * t[0] + t[1]
    if d == 3:
        return 222 + 36 * _front(t[0], t[1]) + t[2]
    if d == 4:
        for j in range(3):
            if t[j] // 6 == t[j + 1] // 6:
                a, b, c, e = _rotate(t, t[j])
                gap = e // 6 - c // 6
                if gap > 3:
                    c, e = e, c
                    gap = 6 - gap
                right = _front(c % 6, 6 * gap + e % 6)
                return 3570 + 129 * (21 * (c // 6) + _pair(a, b)) + right
        for i in t:
            a, b, c, e = _rotate(t, i)
            if b // 6 == 1:
                p = (c // 6, e // 6)
                if p == (2, 3) or p == (2, 4) or p == (3, 4):
                    block = int(p == (2, 4)) + 2 * int(p == (3, 4))
                    left = 6 * (b % 6) + a
                    right = 6 * (e % 6) + c % 6
                    return 19824 + 1296 * block + 36 * left + right
    k = t[2]
    abc = k * (k + 1) * (k + 2) // 6 + _pair(t[0], t[1])
    return 23712 + 21 * abc + _pair(t[3], t[4])

def _term(t, x, columns, addresses, weights):
    d = len(t)
    span = _pos(t[-1]) - _pos(t[0])
    if span > (0, 0, 6, 8, 9, 0)[d]:
        return
    if sum(int(i % 6 == 3 or i % 6 == 5) for i in t) % 2:
        return
    rev = _mirror(t, -1)
    if d == 3:
        a = _pos(t[1]) - _pos(t[0])
        b = span - a
        if a > b or b > 12 - span or (a == b and t > rev):
            return
    elif t > rev:
        return
    if d == 4:
        gap = 12 - span
        for j in range(1, 4):
            diff = _pos(t[j]) - _pos(t[j - 1])
            if diff > gap:
                return
            if diff == gap:
                r = _rotate(t, t[j])
                if r < t or _mirror(r, -1) < t:
                    return
    sign = 1 - 2 * (sum(int(i % 6 == 2 or i % 6 == 3)
                        for i in t) % 2)
    if sign < 0 and t == rev:
        return
    levels = (
        (0.,),
        (.13,),
        (.12, .055, .033, .018, .012, .008, .006),
        (.0065, .0045, .0023, .0015, .00092, .00060,
         .00046, .00031, .00022),
        (.00063, .00038, .00018, .000108, .000070,
         .000049, .000037, .000025, .000018, .000012),
        (.000046,)
    )
    scale = levels[d][span]
    if d >= 3:
        local = (.76, .95, .88, 1.08, 1., 1.03)
        remote = (.43, .93, .62, .90, 1.06, 1.08)
        factors = remote if span >= 3 else local
        for i in t:
            scale *= factors[i % 6]
    z = x[t[0]]
    for i in t[1:]:
        z = z * x[i]
    columns.append(scale * z.reshape(12, -1).sum(axis=0))
    if d == 3:
        rev = _mirror(t, 1)
    addresses.append((_address(t), _address(rev), sign))
    weights.append(scale)

def fit(X, y):
    g, extra = _coords(X)
    n = len(y)
    strain = np.sum(g * g, axis=1) @ np.array((1., .85, 1., 1., .85, .65))
    wt = (.2 + .8 * strain / max(1.e-12, np.mean(strain))) ** -3.
    wt /= np.sum(wt)
    root = np.sqrt(n * wt)
    r = g[:, [0, 5, 4, 3, 2, 1], :].copy()
    r[:, :, 2:4] *= -1.
    r[:, :, 4:] = np.roll(r[:, :, 4:], -1, axis=1)
    x = _expand(np.concatenate((g, r), axis=0))
    cols = []
    ids = []
    scales = []
    for i in range(6):
        _term((i,), x, cols, ids, scales)
        for j in range(i, 36):
            _term((i, j), x, cols, ids, scales)
            if j >= 24:
                continue
            for k in range(j, 36):
                if j < 18:
                    _term((i, j, k), x, cols, ids, scales)
                for l in range(k, 36):
                    _term((i, j, k, l), x, cols, ids, scales)
                    for m in range(l, 6):
                        _term((i, j, k, l, m), x, cols, ids, scales)
    for i in range(extra.shape[1]):
        cols.append(extra[:, i])
    f = np.stack(cols)
    mu = f @ wt
    f -= mu[:, None]
    f *= root
    ym = np.mean(y)
    ym += (y - ym) @ wt
    lam, q = np.linalg.eigh(f.T @ f)
    lam = np.maximum(lam, 0.)
    z = q.T @ ((y - ym) * root)
    lo = max(2, n // 2)
    lower = np.mean(z[1:lo] ** 2)
    start = n - max(4, n // 6)
    end = n - max(1, n // 20)
    prior = np.mean((z[start:end] ** 2 - lower)
                    / np.maximum(lam[start:end], 1.e-12))
    prior = max(.035, prior)
    reg = max(1.e-11, .08 * lower / prior,
              lower / prior - np.mean(lam[1:lo]))
    coef = f @ (q @ (z / (lam + reg)))
    bias = ym - mu @ coef
    count = len(ids)
    state = (bias, coef[count:].copy(), coef[:count] * np.asarray(scales),
             np.asarray(ids, dtype=np.int32))
    return state, int(1 + len(coef)), 0

def predict(state, X):
    bias, extra_coef, poly, ids = state
    n = len(X)
    if n == 0:
        return np.empty(0)
    g, extra = _coords(X)
    x = _expand(g)
    u = np.zeros(24888)
    np.add.at(u, ids[:, 0], poly)
    np.add.at(u, ids[:, 1], poly * ids[:, 2])
    p = np.empty((129, x.shape[1]))
    for j in range(24):
        b = _front(0, j)
        m = min(6, j + 1)
        p[b:b + m] = x[:m] * x[j]
    e = np.sum(x[:6] * (u[:6, None] + u[6:222].reshape(6, 36) @ x), axis=0)
    v = u[222:3570].reshape(93, 36) @ x
    joint = u[3570:19824].reshape(126, 129) @ p
    v[:21] += joint[:21]
    for k in range(1, 6):
        part = joint[21 * k:21 * (k + 1)]
        v[:21, :-k * n] += part[:, k * n:]
        v[:21, -k * n:] += part[:, :k * n]
    blocks = u[19824:23712].reshape(3, 36, 36)
    near = p[21:57]
    v[21:57] += np.roll(blocks[0] @ near + blocks[1] @ p[57:93],
                        -2 * n, axis=1)
    v[21:57] += np.roll(blocks[2] @ near, -3 * n, axis=1)
    v *= p[:93]
    e += np.sum(v, axis=0)
    t = u[23712:].reshape(56, 21) @ p[:21]
    for j in range(6):
        a = j * (j + 1) * (j + 2) // 6
        m = (j + 1) * (j + 2) // 2
        t[a:a + m] *= p[:m]
        e += np.sum(t[a:a + m], axis=0) * x[j]
    return bias + extra @ extra_coef + e.reshape(6, -1).sum(axis=0)
