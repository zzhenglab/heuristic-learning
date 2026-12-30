import numpy as np

def _dot(a, b):
    return np.sum(a * b, axis=2)

def _unit(a):
    return a / np.sqrt(_dot(a, a))[:, :, None]

def _resonance(t):
    q = t * t
    a = np.sum(q, axis=1)
    b = .5 * (a * a - np.sum(q * q, axis=1))
    b -= np.sum(q * np.roll(q, 1, axis=1), axis=1)
    c = t[:, 0] * t[:, 2] * t[:, 4] + t[:, 1] * t[:, 3] * t[:, 5]
    x = np.sqrt(3. * a)
    for j in range(5):
        d = x * x - a
        x -= (d * d - 4. * b - 8. * c * x) / (4. * x * d - 8. * c)
    return (4. / 3.) * np.sum(t, axis=1) - 2. * x

def _coordinates(X):
    c = X[:, :6]
    h = X[:, 6:] - c
    e = np.roll(c, -1, axis=1) - c
    rh = np.sqrt(_dot(h, h))
    rc = np.sqrt(_dot(e, e))
    h = h / rh[:, :, None]
    u = e / rc[:, :, None]
    v = -np.roll(u, 1, axis=1)
    a = np.arccos(np.clip(_dot(u, v), -1., 1.))
    b = np.arccos(np.clip(_dot(u, h), -1., 1.))
    d = np.arccos(np.clip(_dot(v, h), -1., 1.))
    pi = _unit(np.cross(u - h, v - h))
    adj = np.roll(pi, -1, axis=1)
    tilt = np.clip(_dot(pi, h), -1., 1.)
    p = 3. * np.arcsin(tilt)
    width = np.sqrt(np.maximum(1.e-12, 1. - tilt * tilt))
    t = _dot(np.cross(pi, adj), u)
    t = t / (width * np.roll(width, -1, axis=1))
    hopping = np.exp(-2.25 * (rc - 1.40))
    axial = tilt * np.roll(tilt, -1, axis=1)
    transverse = _dot(pi, adj) + axial
    bond = _resonance(hopping)
    twisted = _resonance(hopping * transverse)
    full = _resonance(hopping * (transverse + 2.1 * axial))
    electronic = 30. * np.stack((bond, twisted - bond, full - twisted))
    x = np.stack((
        -np.expm1(-1.90 * (rh - 1.09)) / 1.90,
        -np.expm1(-1.85 * (rc - 1.40)) / 1.85,
        a - 2. * np.pi / 3. + .24 * (2. * np.pi - a - b - d),
        (b - d) * .5,
        p, t
    ), axis=0)
    return x, electronic

def _radial(X):
    c = X[:, :6]
    h = X[:, 6:]
    channels = []
    totals = []
    for A, B, shift, radius, rate, width, strength in (
        (c, c, 1, 1.400, 1.85, .030, 1.10),
        (c, h, 0, 1.090, 1.90, .026, .52),
        (c, c, 2, 2.425, 3.20, .050, 1.00),
        (c, c, 3, 2.800, 3.20, .060, .65),
        (c, h, 1, 2.162, 3.20, .060, .69),
        (c, h, -1, 2.162, 3.20, .060, .69),
        (c, h, 2, 3.413, 3.20, .070, .42),
        (c, h, -2, 3.413, 3.20, .070, .42),
        (c, h, 3, 3.890, 3.20, .075, .35),
        (h, h, 1, 2.490, 3.20, .096, .67),
        (h, h, 2, 4.313, 3.20, .090, .33),
        (h, h, 3, 4.980, 3.20, .080, .25)
    ):
        delta = A - np.roll(B, -shift, axis=1)
        r = np.sqrt(_dot(delta, delta))
        z = np.expm1(rate * (radius - r))
        totals.append(np.sum(z, axis=1))
        channels.append(z * (strength / (rate * width)))
    linear = np.array((
        .8 * totals[2], .3 * totals[3],
        .6 * (totals[4] + totals[5]),
        .08 * (totals[6] + totals[7]),
        .03 * totals[8], .3 * totals[9],
        .03 * totals[10], .01 * totals[11]
    ))
    F = np.stack(channels, axis=1)
    mirror = np.array([0, 1, 2, 3, 5, 4, 7, 6, 8, 9, 10, 11])
    shifts = np.array([1, 0, 2, 3, 0, 0, 0, 0, 0, 1, 2, 3])
    G = F[:, mirror[:, None], (-np.arange(6) - shifts[:, None]) % 6]
    H = np.stack((F, G), axis=2)
    flat = H.reshape(len(X), 12, 12)
    ij = np.triu_indices(12)
    features = [linear]
    for k in range(4):
        shifted = np.roll(H, -k, axis=3).reshape(len(X), 12, 12)
        cov = flat @ shifted.transpose(0, 2, 1)
        if k == 0 or k == 3:
            cov = cov[:, ij[0], ij[1]]
        else:
            cov = cov.reshape(len(X), -1)
        features.append(.009 * cov.T)
    return np.vstack(features)

def _orbits():
    z = np.arange(36)
    offset = np.array([0, 1, 0, 0, 0, 1])
    odd = np.array([0, 0, 0, 1, 1, 0])
    patch = z[(z % 6 <= 1) | ((z % 6 == 5) & (offset[z // 6] == 1))]
    g = np.arange(12)[:, None, None]
    rows = []
    cols = []
    signs = []
    weights = []
    t = z[:, None]
    for degree in range(1, 5):
        if degree > 1:
            available = z
            if degree == 4:
                available = patch
                t = t[np.all(np.isin(t, patch), axis=1)]
            i, j = np.nonzero(t[:, -1, None] <= available[None, :])
            t = np.column_stack((t[i], available[j]))
        f = t[np.sum(t >= 24, axis=1) % 2 == 0]
        if degree < 4:
            f = f[f[:, 0] % 6 == 0]
        channel = f // 6
        site = f % 6
        reverse = -site - offset[channel]
        codes = 6 * channel + (g + np.where(g >= 6, reverse, site)) % 6
        codes.sort(axis=2)
        keys = np.sum(codes * (36 ** np.arange(degree)), axis=2)
        _, keep = np.unique(keys.min(axis=0), return_index=True)
        parity = 1 - 2 * (np.sum(odd[channel], axis=1) % 2)
        vanish = np.any(keys[6:] == keys[:1], axis=0) & (parity < 0)
        keep = keep[~vanish[keep]]
        repeats = np.sum(keys[:, keep] == keys[:1, keep], axis=0)
        loc = np.sort(2 * site[keep] + offset[channel[keep]], axis=1)
        cyclic = np.concatenate((loc, loc[:, :1] + 12), axis=1)
        span = 12 - np.max(np.diff(cyclic, axis=1), axis=1)
        if degree == 1:
            prior = np.ones(len(keep)) * .45
        elif degree == 2:
            prior = .32 / (1. + .21 * span ** 2)
        elif degree == 3:
            prior = .008 / (1. + .51 * span ** 2 + .029 * span ** 4)
        else:
            prior = .00054 / (1. + 1.20 * span ** 2 + .075 * span ** 4)
        if degree >= 3:
            modes = channel[keep]
            ch = np.sum(modes == 0, axis=1)
            terminal = .95 * ch + .38 * np.sum(modes == 3, axis=1)
            prior *= (1. + .25 * span ** 2) ** (-terminal)
            prior *= 1.11 ** np.sum(modes == 1, axis=1)
            if degree == 4:
                prior *= .75 ** ch
        ids = np.zeros((12, len(keep), 4), dtype=int)
        ids[:, :, 4-degree:] = codes[:, keep] + 1
        i, j, k, l = ids.transpose(2, 0, 1)
        rows.append(i + j * (j + 1) // 2)
        cols.append(k + l * (l + 1) // 2)
        signs.append(np.where(g[:, :, 0] >= 6, parity[keep], 1))
        weights.append(prior / repeats)
    return (np.concatenate(rows, axis=1),
            np.concatenate(cols, axis=1),
            np.concatenate(signs, axis=1),
            np.concatenate(weights))

def _pairs(x, mu, scale):
    xx = (x - mu[:, None, None]) / scale[:, None, None]
    xx = xx.transpose(0, 2, 1).reshape(36, -1)
    xx = np.vstack((np.ones((1, xx.shape[1])), xx))
    j, i = np.tril_indices(37)
    return xx[i] * xx[j]

def fit(X, y):
    x, electronic = _coordinates(X)
    mu = np.mean(x, axis=(1, 2))
    mu[3:] = 0.
    scale = np.sqrt(np.mean((x - mu[:, None, None]) ** 2, axis=(1, 2)))
    scale = np.maximum(scale, 1.e-8)
    Q = _pairs(x, mu, scale)
    a, b, s, prior = _orbits()
    D = np.zeros((len(prior), len(y)))
    for j in range(12):
        D += (Q[a[j]] * Q[b[j]]) * s[j, :, None]
    D *= prior[:, None]
    D = np.vstack((D, electronic, _radial(X)))
    base = np.mean(y)
    radius = np.maximum(.20, 1. + (y - base) / 9.15)
    mass = 1. / (.45 + .55 * radius ** 4)
    mass /= np.sum(mass)
    root = np.sqrt(len(y) * mass)
    center = D @ mass
    ym = base + (y - base) @ mass
    D -= center[:, None]
    D *= root[None, :]
    vals, U = np.linalg.eigh(D.T @ D)
    vals = np.maximum(vals, 0.)
    target = ((y - ym) * root) @ U
    tail = slice(1, max(2, len(y) // 4))
    noise = max(2.5e-5, np.mean(target[tail] ** 2 - vals[tail]))
    alpha = U @ (target / (vals + noise))
    w = D @ alpha
    intercept = ym - center @ w
    w[:len(prior)] *= prior
    state = (mu, scale, intercept, w)
    return state, int(mu.size + scale.size + w.size + 1), 0

def predict(state, X):
    mu, scale, intercept, w = state
    if len(X) == 0:
        return np.empty(0)
    x, electronic = _coordinates(X)
    Q = _pairs(x, mu, scale)
    a, b, s, prior = _orbits()
    n = len(prior)
    W = np.zeros((703, 703))
    np.add.at(W, (a, b), s * w[None, :n])
    low = np.arange(37)
    low = low * (low + 1) // 2
    energy = np.sum((W[low] @ Q) * Q[low], axis=0)
    W[low] = 0.
    rows = np.flatnonzero(np.any(W != 0., axis=1))
    cols = np.flatnonzero(np.any(W != 0., axis=0))
    active = W[np.ix_(rows, cols)]
    energy += np.sum((active @ Q[cols]) * Q[rows], axis=0)
    return intercept + energy + w[n:n+3] @ electronic + w[n+3:] @ _radial(X)
