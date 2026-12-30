import numpy as np

def _dot(a, b):
    return np.einsum('ij,kj->ik', a, b, optimize=False)

def _dist(a, b, gram):
    u = np.einsum('ij,ij->i', a, a)
    v = np.einsum('ij,ij->i', b, b)
    return np.maximum(u[:, None] + v[None, :] - 2. * gram, 0.)

def _features(x, radii):
    c = x['c'][:, 1:]
    v = np.maximum(x['v'], 1.e-8)
    r = np.cbrt(v)
    d = np.maximum(x['d'], 1.e-8)
    lo = np.maximum(x['lo'], 1.e-8)
    hi = np.maximum(x['hi'], 1.e-8)
    sd = x['s']
    z = np.arange(1, 104)
    ends = np.array([0, 2, 10, 18, 36, 54, 86, 118])
    p = np.searchsorted(ends, z)
    k = z - ends[p - 1]
    g = np.where(k <= 2, k, np.maximum(3, 18 - ends[p] + z))
    g[1] = 18
    val = np.where(g <= 12, g, g - 10)
    tr = (g >= 3) & (g <= 12)
    bond = np.where(tr, 1 + .8 * np.minimum(g - 1, 12 - g),
                    np.minimum(val, 8 - val))
    en = (g + 2.) / (p + .5) ** .7
    en[0] = en[5] * .9
    donor = np.where(g <= 14, np.minimum(val, 4.), 0.)
    accept = np.where(g >= 15, 18. - g, 0.)
    strength = np.log((bond + .5) / np.maximum(radii[:, 1], .3) ** 3)
    tab = np.column_stack((np.sqrt(z), p, g, val, bond, en,
                           tr, g >= 13, donor, accept, strength, radii))
    m = _dot(c, tab.T)
    spread = np.sqrt(np.maximum(0., _dot(c, (tab * tab).T) - m * m))
    transfer = np.minimum(m[:, 8], m[:, 9])
    chemistry = np.column_stack((m, spread, np.sum(c * c, 1),
                                  np.sum(np.sqrt(c), 1), transfer,
                                  spread[:, 5] * transfer, m[:, 6] * m[:, 3]))
    groups = np.sqrt(_dot(c, np.eye(18)[g - 1].T))
    e = np.column_stack((.52 * p, .56 * g, .32 * bond, 1.55 * radii))
    u, q = np.linalg.eigh(np.exp(-.5 * _dist(e, e, e @ e.T)))
    sub = _dot(c, (q[:, -28:] * np.sqrt(np.maximum(u[-28:], 0.))).T)
    sub /= np.maximum(np.sqrt(np.sum(sub * sub, 1, keepdims=True)), 1.e-8)
    groups = np.column_stack((.8 * groups, .6 * sub))
    a = np.maximum(m[:, -2], .1)
    b = np.maximum(m[:, -1], .1)
    length = np.column_stack((
        np.log(r), np.log(d[:, 0]), np.log(d[:, 3]),
        np.log(d[:, 7]), np.log(d[:, 15]), np.log(lo[:, 0]),
        np.log(hi[:, 0]), np.log(r / a), np.log(d[:, 0] / b),
        np.log((.1 + m[:, 3]) / v), np.log((.5 + m[:, 4]) / v),
        np.log((1. + m[:, 5]) / v), np.log(b / r),
        np.log((.5 + m[:, 4]) / (d[:, 0] * v)),
        np.log((.5 + m[:, 4]) / (d[:, 3] ** 3)),
        np.log((.5 + transfer) / v)))
    t = d / r[:, None]
    rel = np.log(d / d[:, :1])
    gap = np.diff(rel, axis=1)
    shape = np.column_stack((
        np.log(t), np.arcsinh(8. * sd / d),
        np.log(lo / d), np.log(hi / d),
        np.mean(np.log(t[:, :4]), 1), np.mean(sd / d, 1),
        np.max(gap, 1), np.max(gap[:, :6], 1),
        np.sum(np.exp(-(rel / .1) ** 2), 1),
        np.sum(np.exp(-(rel / .24) ** 2), 1),
        np.log(np.mean(t ** -6, 1)),
        np.log(np.mean(t ** -12, 1)),
        np.log(np.mean((hi / r[:, None]) ** -6, 1)),
        np.log(np.mean((lo / r[:, None]) ** -6, 1))))
    return np.sqrt(c), groups, chemistry, length, shape

def _norm(f, mu, scale, dtype):
    out = [np.ascontiguousarray(q, dtype=dtype) for q in f[:2]]
    start = 0
    for q in f[2:]:
        end = start + q.shape[1]
        w = np.clip((q - mu[start:end]) / scale[start:end], -4., 4.)
        out.append(np.ascontiguousarray(w / np.sqrt(q.shape[1]), dtype=dtype))
        start = end
    return tuple(out)

def _matern(d):
    t = np.sqrt(d)
    return (1. + t) * np.exp(-t)

def _kernel(a, b, train):
    def gram(x, y):
        return x @ y.T if train else _dot(x, y)
    h = gram(a[0], b[0])
    g = gram(a[1], b[1])
    ss = a[5][:, None] * b[5][None, :]
    out = .6 + 2.6 * gram(a[0] ** 2, b[0] ** 2)
    out += ss * (.24 * h * h + .18 * g * g + .26 * h * g)
    u = gram(a[2], b[2])
    out += .28 * u
    chem = _matern(3.8 * _dist(a[2], b[2], u))
    out += ss * (.38 + .13 * h) * chem
    length = gram(a[3], b[3])
    out += (.29 + ss * (.15 * h + .075 * u)) * length
    ds = 1.42 * _dist(a[3], b[3], length)
    u = gram(a[4], b[4])
    out += .075 * ss * u
    ds += 3.65 * _dist(a[4], b[4], u)
    out += ss * (.33 + .38 * chem + .29 * g + .49 * h) * _matern(ds)
    return out

def _rows(f, s):
    return tuple(q[s] for q in f)

def _design(f):
    c = f[0].astype(np.float64) ** 2
    return np.column_stack((np.ones(len(c)), 1.6 * c, .45 * f[1],
                            .65 * f[2], .8 * f[3], .5 * f[4],
                            .5 * c * f[3][:, :1] * np.sqrt(f[3].shape[1])))

def _soft(y):
    return np.clip(10. ** (.62 * (1.92 - y)), .52, 2.5)

def _amp(s):
    return np.minimum(s ** .58, s ** .32)

def _pilot(f, target, base):
    a = _design(f)
    weight = np.ones(len(a))
    for step in range(3):
        aw = a.T * weight
        coef = np.linalg.solve(aw @ a + .45 * np.eye(a.shape[1]),
                               aw @ target)
        pred = a @ coef
        err = target - pred
        weight = 1. / np.sqrt(1. + (err / .085) ** 2)
    soft = _soft(pred + base)
    unusual = np.maximum(np.abs(err) / (.122 * np.sqrt(soft)) - 1., 0.)
    noise = .105 * soft * (1. + 1.2 * unusual ** 2.5)
    return coef, noise, _amp(soft).astype(np.float32)

def _back(L, blocks, x):
    for s in reversed(blocks):
        j = s.stop
        x[s] = L[s, s].T @ (x[s] - L[j:, s].T @ x[j:])
    return x

def _solve(f, y, noise):
    n = len(y)
    L = np.empty((n, n), dtype=np.float32)
    a = np.empty(n, dtype=np.float64)
    blocks = [slice(i, min(n, i + 448)) for i in range(0, n, 448)]
    for s in blocks:
        i, j = s.start, s.stop
        k = _kernel(_rows(f, s), _rows(f, slice(i, n)), True)
        if i:
            k -= L[s, :i] @ L[i:, :i].T
        k.flat[::k.shape[1] + 1] += noise[s]
        b = j - i
        t = np.linalg.cholesky(k[:, :b].astype(np.float64))
        inv = np.linalg.inv(t).astype(np.float32)
        L[s, s] = inv
        if j < n:
            L[j:, s] = k[:, b:].T @ inv.T
        a[s] = inv @ (y[s] - L[s, :i] @ a[:i])
    a = _back(L, blocks, a)
    score = np.abs(a) * np.sqrt(noise + .25 * f[5] ** 2)
    idx = np.argsort(score)[-896:]
    idx = idx[score[idx] > .05]
    if len(idx):
        z = np.zeros((n, len(idx)), np.float32)
        z[idx, np.arange(len(idx))] = 1.
        for s in blocks:
            i = s.start
            z[s] = L[s, s] @ (z[s] - L[s, :i] @ z[:i])
        q = (z.T @ z).astype(np.float64)
        prec = q.diagonal().copy()
        cut = .097 + .031 * np.clip(1. - noise[idx] * prec, 0., 1.)
        excess = a[idx] ** 2 / (prec * cut ** 2) - 1.
        use = np.flatnonzero(excess > 0.)
        if len(use):
            q = q[np.ix_(use, use)]
            q.flat[::len(use) + 1] += prec[use] / excess[use]
            correction = z[:, use] @ np.linalg.solve(q, a[idx[use]])
            a -= _back(L, blocks, correction)
    return a

def fit(x, y):
    c = x['c'][:, 1:]
    v = np.maximum(x['v'], 1.e-8)
    geom = np.column_stack((np.cbrt(v), x['d'][:, 0]))
    ref = geom.mean(0)
    radii = ref + np.linalg.solve(
        c.T @ c + .55 * np.eye(c.shape[1]), c.T @ (geom - ref))
    raw = _features(x, radii)
    u = np.column_stack(raw[2:])
    mu = u.mean(0)
    scale = np.maximum(u.std(0), 1.e-6)
    f = _norm(raw, mu, scale, np.float32)
    volume = (4. / 3.) * np.log10(v / 17.)
    target = y + volume
    bias = np.mean(target)
    coef, noise, softness = _pilot(f, target - bias, bias - volume)
    f = f + (softness,)
    alpha = _solve(f, target - bias, noise)
    return (alpha, bias, radii, coef), (mu, scale) + f

def predict(x, state):
    (alpha, bias, radii, coef), buffers = state
    mu, scale = buffers[:2]
    f = tuple(q.astype(np.float64) for q in buffers[2:])
    obs = _norm(_features(x, radii), mu, scale, np.float64)
    ans = bias - (4. / 3.) * np.log10(np.maximum(x['v'], 1.e-8) / 17.)
    pilot = np.einsum('ij,j->i', _design(obs), coef, optimize=False)
    obs = obs + (_amp(_soft(pilot + ans)),)
    for i in range(0, len(ans), 128):
        s = slice(i, i + 128)
        k = _kernel(_rows(obs, s), f, False)
        ans[s] += np.einsum('ij,j->i', k, alpha, optimize=False)
    return ans
