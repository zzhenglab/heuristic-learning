import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, minres

_Z = np.array([
    3, 4, 5, 11, 12, 13, 14,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    55, 56, 57, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83
])
_GROUP = np.array([
    1, 2, 13, 1, 2, 13, 14,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
], dtype=float)
_CHI = np.array([
    .98, 1.57, 2.04, .93, 1.31, 1.61, 1.90,
    .82, 1., 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88,
    1.91, 1.90, 1.65, 1.81, 2.01, 2.18,
    .82, .95, 1.22, 1.33, 1.60, 2.16, 2.20, 2.28, 2.20, 1.93,
    1.69, 1.78, 1.96, 2.05, 2.10,
    .79, .89, 1.10, 1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28,
    2.54, 2., 1.62, 2.33, 2.02
])
_VAL = np.array([
    1, 2, 3, 1, 2, 3, 4,
    1, 2, 3, 4, 5, 4, 3.5, 3, 2.5, 2, 2, 2, 3, 4, 3,
    1, 2, 3, 4, 5, 6, 4, 3, 2, 1, 2, 3, 4, 3, 4,
    1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 3, 2, 2, 3, 3
], dtype=float)
_AN = np.array([
    [3, 0, 0, 0], [2, 1, 0, 0], [1, 2, 0, 0],
    [1, 1, 1, 0], [0, 3, 0, 0], [0, 2, 1, 0],
    [0, 2, 0, 1]
], dtype=float)
_Q = np.array([9., 8., 7., 6., 6., 5., 6.])
_D = 52
_T = 7

def _norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))

def _parse(X):
    n = len(X)
    sites = np.searchsorted(_Z, X[:, :2])
    an = X[:, 2:5]
    nn = np.sum(an == 7, axis=1)
    nf = np.sum(an == 9, axis=1)
    ns = np.sum(an == 16, axis=1)
    t = np.where(nn > 0, 3 - nn + nf, 4 + nf + 2 * ns)
    t = t.astype(np.int64)
    a = X[:, 5]
    xyz = X[:, 6:].reshape(n, 5, 3)
    d = xyz[:, None, 2:] - xyz[:, :2, None]
    d -= np.rint(d)
    dist = np.sum(d * d, axis=(2, 3))
    reverse = (dist[:, 0] + .08 < dist[:, 1]).astype(np.int64)
    rows = np.arange(n)
    i = sites[rows, reverse]
    j = sites[rows, 1 - reverse]
    bx = d[rows, 1 - reverse]
    axis = np.argmax(np.abs(bx), axis=2)
    normal = np.eye(3)[axis]
    axial = np.sum(bx * normal, axis=2)
    bx = bx - .5 * normal * np.sign(axial)[:, :, None]
    ab = xyz[rows, reverse] - xyz[rows, 1 - reverse]
    ab -= np.floor(ab) + .5
    xm = np.mean(bx, axis=1)
    spread = bx - xm[:, None]
    tilt = bx - normal * np.sum(bx * normal, axis=2)[:, :, None]
    g = np.column_stack((
        _norm(xm - ab), _norm(xm), _norm(ab),
        np.sqrt(np.mean(np.sum(spread * spread, axis=2), axis=1)),
        np.sqrt(np.mean(np.sum(tilt * tilt, axis=2), axis=1)),
        np.sqrt(np.mean((np.abs(axial) - .5) ** 2, axis=1))
    ))
    g = np.arcsinh(g * a[:, None] / .095)
    ax = np.argmax(np.abs(d[rows, 1 - reverse, :, 0]), axis=1)
    axx = bx[rows, ax, 0]
    eq = (np.sum(bx[:, :, 0], axis=1) - axx) * .5
    ux = ab[:, 0]
    polar = np.column_stack((
        np.abs(ux), np.abs(axx), np.abs(eq),
        np.abs(ux - axx), np.abs(ux - eq), np.abs(axx - eq)
    ))
    polar = np.arcsinh(polar * a[:, None] / .024)
    return (t, i, j), a, np.column_stack((g, polar))

def _codes(idx):
    t, i, j = idx
    return (t * _D + i) * _D + j

def _grid(idx, y):
    return np.bincount(
        _codes(idx), weights=y, minlength=_T * _D * _D
    ).reshape(_T, _D, _D)

def _inverse(count):
    m = np.zeros((_T, 2 * _D, 2 * _D))
    m[:, :_D, _D:] = count
    m[:, _D:, :_D] = count.transpose(0, 2, 1)
    u = np.arange(2 * _D)
    m[:, u, u] = np.concatenate(
        (count.sum(axis=2), count.sum(axis=1)), axis=1
    ) + 1.e-8
    v = np.concatenate((np.ones(_D), -np.ones(_D)))
    m += .35 * np.outer(v, v)
    return np.linalg.inv(m)

def _main(idx, inv, y):
    t, i, j = idx
    s = _T * _D
    a = np.bincount(t * _D + i, weights=y, minlength=s)
    b = np.bincount(t * _D + j, weights=y, minlength=s)
    rhs = np.stack((a.reshape(_T, _D), b.reshape(_T, _D)), axis=1)
    return (inv @ rhs.reshape(_T, 2 * _D, 1)).reshape(_T, 2, _D)

def _evalmain(idx, main):
    t, i, j = idx
    return main[t, 0, i] + main[t, 1, j]

def _center(main):
    return main - main.mean(axis=2, keepdims=True)

def _sq(x):
    return cdist(x, x, metric="sqeuclidean")

def _anion_prior():
    dq = (_Q[:, None] - _Q[None, :]) ** 2
    ds = _sq(_AN)
    return (.57 * np.exp(-dq / 6.2 - ds / 15.)
            + .28 * np.exp(-ds / 5.)
            + .15 * np.exp(-dq / 2.8))

def _cation_prior(my, ml):
    period = np.searchsorted([2, 10, 18, 36, 54, 86], _Z) + 1.
    block = (_GROUP >= 13).astype(float)
    metal = ((_GROUP >= 3) & (_GROUP <= 12)).astype(float)
    x = np.column_stack((
        _GROUP / 3.2, period / 2.2, _CHI / .58, _VAL / 1.8,
        block * 1.3, metal * .7
    ))
    physical = (1. + .5 * _sq(x)) ** -1.45
    same = (_GROUP[:, None] == _GROUP[None, :]).astype(float)
    same *= np.exp(-.115 * (period[:, None] - period[None, :]) ** 2)
    cy = _center(my)
    cl = _center(ml)
    ym = cy.mean(axis=0)
    lm = cl.mean(axis=0)
    profile = np.column_stack((
        ym.T / .52, lm.T / .165,
        (cy - ym[None]).reshape(2 * _T, _D).T / .68,
        (cl - lm[None]).reshape(2 * _T, _D).T / .18
    ))
    learned = (1. + .32 * _sq(profile)) ** -1.35
    return .24 * same + .31 * physical + .45 * learned

def _corr(k):
    d = np.sqrt(np.maximum(np.diag(k), 1.e-15))
    return k / d[:, None] / d[None, :]

def _regularize(gram, prior, weight, power, floor):
    var = np.maximum(np.diag(gram), 0.)
    avg = max(float(var.mean()), 1.e-16)
    eye = np.eye(len(prior))
    corr = _corr(gram + .025 * avg * eye)
    k = weight * corr + (.95 - weight) * prior + .05 * eye
    val, vec = np.linalg.eigh(k)
    k = (vec * np.maximum(val, floor)) @ vec.T
    scale = ((.30 + var / avg) / 1.30) ** power
    return _corr(k) * scale[:, None] * scale[None, :]

def _spatial(x, prior, rate, weight, power):
    x = x.reshape(_D, -1)
    gram = x @ x.T
    diag = np.diag(gram).copy()
    gram /= rate
    np.fill_diagonal(gram, diag)
    return _regularize(gram, prior, weight, power, .071)

def _channel(x, present, prior, weight):
    a = x.reshape(_T, -1)
    m = present.reshape(_T, -1).astype(float)
    rms = np.sqrt((a * a).sum(axis=1) /
                  np.maximum(m.sum(axis=1), 1.))
    lim = 5. * rms[:, None] + 1.e-12
    a = lim * np.tanh(a / lim) * m
    gram = (a @ a.T) / np.maximum(m @ m.T, 1.)
    return _regularize(gram, prior, weight, .41, .035)

def _separate(x, mask, fraction, sign):
    xt = x.transpose(0, 2, 1)
    mt = mask.transpose(0, 2, 1)
    both = mask & mt
    return np.where(both, .5 * (x + sign * xt),
                    fraction * (x + sign * xt))

def _amplitude(channel):
    amp = channel.sum(axis=1)
    return amp / np.sqrt(max(float(amp.sum()), 1.e-12))

def _modes(r, h, observed, pair, fraction, sign, cp, tp):
    u = _separate(r, observed, fraction, sign)
    v = _separate(h, observed, fraction, sign)
    mask = observed | observed.transpose(0, 2, 1)
    channel = _channel(u * pair, pair, tp, .72)
    amp = _amplitude(channel)
    basis = amp[:, None, None]
    den = np.sum(mask * basis ** 2, axis=0) + .025
    mu = np.sum(u * basis, axis=0) / den
    mv = np.sum(v * basis, axis=0) / den
    du = (u - basis * mu) * mask
    dv = (v - basis * mv) * mask
    common = np.concatenate((mu, mv), axis=1)
    varying = np.concatenate((du, dv, .30 * u, .30 * v), axis=0)
    ks = _spatial(common, cp, .985, .47, .26)
    kv = _spatial(varying.transpose(1, 0, 2), cp,
                  max(.70, float(mask.mean())), .46, .26)
    contrast = channel - np.outer(amp, amp)
    return ks, kv, amp, contrast

def _terms(idx, count, ry, rl, cp):
    mask = count > 0
    den = np.maximum(count, 1.)
    r = _grid(idx, ry) / den
    h = _grid(idx, rl) / den
    h = h * (.49 * np.sqrt(np.sum(r * r) /
                            max(float(np.sum(h * h)), 1.e-15)))
    p = max(.58, float(mask.mean()))
    rt = r.transpose(0, 2, 1)
    pair = mask & mask.transpose(0, 2, 1)
    pair &= ~np.eye(_D, dtype=bool)[None]
    rho = float(np.sum(r * rt * pair) /
                max(float(np.sum(r * r * pair)), 1.e-15))
    frac = float(np.clip(.5 + .5 * rho, .17, .83))
    tp = _anion_prior()
    full = np.concatenate((r, h), axis=0)
    kl = _spatial(full.transpose(1, 0, 2), cp, p, .46, .28)
    kr = _spatial(full.transpose(2, 0, 1), cp, p, .46, .28)
    td = _channel(r, mask, tp, .69)
    sym = _modes(r, h, mask, pair, frac, 1., cp, tp)
    anti = _modes(r, h, mask, pair, 1. - frac, -1., cp, tp)
    return sym, anti, (kl, kr, None), None, td, frac, None

def _refine_mode(mode, x, cp):
    ks, kv, amp, contrast = mode
    basis = amp[:, None, None]
    common = np.sum(x * basis, axis=0) / (np.sum(amp ** 2) + .025)
    residual = x - basis * common
    varying = np.concatenate((residual, .27 * x), axis=0)
    s = _spatial(common, cp, 1., .67, .27)
    v = _spatial(varying.transpose(1, 0, 2), cp, 1., .67, .26)
    return .44 * ks + .56 * s, .44 * kv + .56 * v, amp, contrast

def _double_center(x):
    u = x - x.mean(axis=1, keepdims=True)
    return u - u.mean(axis=2, keepdims=True)

def _joint(old, x, cp, frac):
    left = x.transpose(1, 0, 2).reshape(_D, -1)
    right = x.transpose(2, 0, 1).reshape(_D, -1)
    features = np.concatenate((left, right), axis=0)
    rho = np.sum(left * right) / max(float(np.sum(left * left)), 1.e-15)
    eta = np.sqrt(np.clip(.55 * rho + .45 * (2. * frac - 1.), 0., .90))
    prior = np.kron(np.array([[1., eta], [eta, 1.]]), cp)
    joint = _regularize(features @ features.T, prior, .705, .28, .065)
    l, r, bridge = old
    la = .20 * l + .80 * joint[:_D, :_D]
    rb = .20 * r + .80 * joint[_D:, _D:]
    link = .80 * joint[:_D, _D:]
    if bridge is not None:
        link += .20 * bridge
    return la, rb, link

def _profiles(x, td):
    val, vec = np.linalg.eigh(td)
    w = (vec * (np.maximum(val, 0.) + .72) ** -.22) @ vec.T
    x = (w @ x.reshape(_T, -1)).reshape(_T, _D, _D)
    scale = np.sqrt(np.mean(np.sum(x * x, axis=2)) + 1.e-15)
    p = x / scale
    ra = (.25 + np.sum(p * p, axis=2)) ** .19
    rb = (.25 + np.sum(p * p, axis=1)) ** .19
    p = p / (ra[:, :, None] * rb[:, None, :])
    p = p / np.sqrt(np.mean(np.sum(p * p, axis=2)) + 1.e-15)
    return np.ascontiguousarray(p)

def _refine(terms, estimate, observed, count, cp):
    sym, anti, common, change, td, frac, oldprofile = terms
    x = _double_center(estimate)
    x += .35 * (count > 0) * (observed - x)
    x = _double_center(x)
    rms = np.sqrt(np.mean(x * x, axis=(1, 2), keepdims=True))
    lim = 5. * rms + 1.e-12
    x = lim * np.tanh(x / lim)
    xt = x.transpose(0, 2, 1)
    sym = _refine_mode(sym, .5 * (x + xt), cp)
    anti = _refine_mode(anti, .5 * (x - xt), cp)
    amp = _amplitude(td)
    basis = amp[:, None, None]
    mu = np.sum(x * basis, axis=0) / (np.sum(amp ** 2) + .025)
    dx = x - mu * basis
    persistent = np.concatenate((mu[None], .26 * x), axis=0)
    varying = np.concatenate((dx, .36 * x), axis=0)
    if change is None:
        change = common
    common = _joint(common, persistent, cp, frac)
    change = _joint(change, varying, cp, frac)
    profile = _profiles(x, td)
    if oldprofile is not None:
        profile = .78 * profile + .22 * oldprofile
    return sym, anti, common, change, td, frac, profile

def _tensor(g, left, right, anion):
    x = (anion @ g.reshape(_T, -1)).reshape(_T, _D, _D)
    return (left @ x) @ right.T

def _mode_kernel(g, mode):
    ks, kv, amp, contrast = mode
    mean = (amp @ g.reshape(_T, -1)).reshape(_D, _D)
    mean = (ks @ mean) @ ks.T
    return (amp[:, None, None] * mean[None]
            + _tensor(g, kv, kv, contrast))

def _role(x, mode):
    left, right, bridge = mode
    out = (left @ x) @ right.T
    if bridge is not None:
        out += (bridge @ np.swapaxes(x, -1, -2)) @ bridge
    return out

def _overlap(mode):
    l, r, b = mode
    c = np.diag(b) / np.sqrt(np.diag(l) * np.diag(r))
    return float(c.mean() ** 2)

def _profile_kernel(g, p, common, change, part):
    left = part * common[0] + (1. - part) * change[0]
    right = part * common[1] + (1. - part) * change[1]
    link = part * common[2] + (1. - part) * change[2]
    pa = p.reshape(-1, _D)
    pb = p.transpose(0, 2, 1).reshape(-1, _D)
    va = pb.T @ g.transpose(0, 2, 1).reshape(-1, _D)
    vb = pa.T @ g.reshape(-1, _D)
    np.fill_diagonal(va, 0.)
    np.fill_diagonal(vb, 0.)
    ma = va @ left + vb @ link.T
    mb = va @ link + vb @ right
    np.fill_diagonal(ma, 0.)
    np.fill_diagonal(mb, 0.)
    ya = (pb @ ma).reshape(_T, _D, _D)
    yb = (pa @ mb).reshape(_T, _D, _D)
    return .5 * (ya.transpose(0, 2, 1) + yb)

def _chem(g, terms):
    sym, anti, common, change, td, frac, profile = terms
    s = _mode_kernel(g, sym)
    h = _mode_kernel(g, anti)
    x = (td @ g.reshape(_T, -1)).reshape(_T, _D, _D)
    if change is None:
        direct = _role(x, common)
        mix = .24
        ws = frac - .12
    else:
        amp = _amplitude(td)
        mean = (amp @ g.reshape(_T, -1)).reshape(_D, _D)
        basis = amp[:, None, None]
        direct = basis * _role(mean, common)[None]
        direct += _role(x - basis * mean[None], change)
        part = float(np.sum(amp * amp) / np.trace(td))
        rho = part * _overlap(common) + (1. - part) * _overlap(change)
        mix = .60
        ws = float(np.clip(frac - .5 * mix * (1. + rho), .04, .36))
    out = (ws * (s + s.transpose(0, 2, 1))
           + (1. - mix - ws) * (h - h.transpose(0, 2, 1))
           + mix * direct)
    if profile is not None:
        out = .755 * out + .245 * _profile_kernel(
            g, profile, common, change, part
        )
    return out

def _features(idx, a, geo, my, ml):
    t, i, j = idx
    cy = _center(my)
    cl = _center(ml)
    q = (_Q[t] - 6.8) / 1.8
    d = np.arcsinh((a - _evalmain(idx, ml)) / .072)
    g = geo[:, :6]
    polar = geo[:, 6:]
    z = np.column_stack((
        (a - 4.12) / .31, .79 * d,
        g * np.array([.29, .36, .25, .30, .24, .28]),
        polar * .105
    ))
    aa = np.column_stack((
        cy[t, 0, i] / .48, cl[t, 0, i] / .16,
        (_CHI[i] - 1.65) / .55, (_VAL[i] - 3.) / 1.8,
        (cy[0, 0, i] - cy[5, 0, i]) / .65
    ))
    bb = np.column_stack((
        cy[t, 1, j] / .48, cl[t, 1, j] / .16,
        (_CHI[j] - 1.65) / .55, (_VAL[j] - 3.) / 1.8,
        (cy[0, 1, j] - cy[5, 1, j]) / .65
    ))
    aa = 2.5 * np.tanh(aa / 2.5)
    bb = 2.5 * np.tanh(bb / 2.5)
    context = np.column_stack((
        np.ones(len(i)), q, _AN[t, 0] / 3.,
        _AN[t, 2], _AN[t, 3], aa, bb
    ))
    u = np.column_stack((
        .29 * d, .19 * (np.sqrt(1. + d * d) - 1.),
        .15 * np.tanh(2. * d), .095 * g
    ))
    small = np.column_stack((
        np.ones(len(i)), q, aa[:, 1], bb[:, 1],
        aa[:, 2], bb[:, 2], d
    ))
    cross = (aa[:, :, None] * bb[:, None, :]).reshape(len(i), 25)
    f = np.column_stack((
        (context[:, :, None] * u[:, None, :]).reshape(len(i), 135),
        .065 * cross, .044 * q[:, None] * cross,
        .043 * (small[:, :, None] * polar[:, None, :]).reshape(len(i), 42)
    ))
    return np.ascontiguousarray(z), np.ascontiguousarray(f)

def _elastic(idx, z, my):
    t, i, j = idx
    r = z[:, 0]
    d = z[:, 1]
    ratio = .31 * r / 4.12
    repulsion = (1. + ratio) ** -9 - 1. + 9. * ratio
    u = np.column_stack((
        .425 * r, .32 * d, .13 * r * r, .13 * r * d,
        .17 * (np.sqrt(1. + d * d) - 1.), .16 * repulsion
    ))
    cy = _center(my)
    cm = cy.mean(axis=0)

    def partner(k, role):
        e = cy[t, role, k]
        chi = (_CHI[k] - 1.65) / .55
        p = np.column_stack((
            e / .48, (e - cm[role, k]) / .26,
            (cy[0, role, k] - cy[5, role, k]) / .65,
            chi, (_VAL[k] - 3.) / 1.8, d * chi
        ))
        return (2.5 * np.tanh(p / 2.5)
                * np.array([.14, .11, .14, .10, .095, .08]))

    va = np.column_stack((u, .38 * z[:, 2], .24 * z[:, 5], partner(j, 1)))
    vb = np.column_stack((u, .38 * z[:, 3], .24 * z[:, 5], partner(i, 0)))
    values = np.column_stack((va, vb))
    m = va.shape[1]
    pos = (t[:, None] + _T * np.arange(m)) * (2 * _D)
    cols = np.column_stack((pos + i[:, None], pos + _D + j[:, None]))
    return csr_matrix((values.ravel(), cols.ravel(),
                       2 * m * np.arange(len(i) + 1)),
                      shape=(len(i), 2 * m * _T * _D))

def _partners(terms):
    common, change, td = terms[2:5]
    if change is None:
        return common[0], common[1], np.zeros((_D, _D))
    amp = _amplitude(td)
    part = np.sum(amp ** 2) / np.trace(td)
    return tuple(part * c + (1. - part) * v
                 for c, v in zip(common, change))

def _elastic_prior(terms):
    l, r, b = _partners(terms)
    joint = np.block([[l, .65 * b], [.65 * b.T, r]])
    channel = .43 * _anion_prior() + .47 * _corr(terms[4]) + .10
    return channel, joint

def _elastic_coeff(x, prior):
    channel, joint = prior
    v = x.reshape(-1, _T, 2 * _D)
    return ((channel @ v) @ joint).ravel()

def _local(z1, z2, t1, t2, kt):
    m = cdist(z1, z2, metric="sqeuclidean")
    m *= .55
    m += 1.
    np.power(m, -1.45, out=m)
    m *= .305
    m += .076 * np.outer(z1[:, 1], z2[:, 1])
    m *= kt[t1[:, None], t2[None, :]]
    return m

def _grouped(x):
    return [np.flatnonzero(x == k) for k in range(_D)]

def _geometry_blocks(idx, z, td):
    t, i, j = idx
    kt = .60 * _anion_prior() + .32 * _corr(td) + .08 * np.eye(_T)
    blocks = []
    for site, other, role in ((i, j, 1), (j, i, 0)):
        for ix in _grouped(site):
            if len(ix):
                v = z[ix]
                b = other[ix]
                h = t[ix]
                blocks.append((ix, b, role, _local(v, v, h, h, kt)))
    return blocks

def _blocks(geometry, terms):
    partners = _partners(terms)
    blocks = []
    for ix, b, role, geom in geometry:
        partner = partners[role]
        k = .72 + .28 * partner[b[:, None], b[None, :]]
        k *= geom
        blocks.append((ix, k))
    return blocks

def _local_predict(idx, z, train, tz, alpha, terms):
    t, i, j = idx
    tt, ti, tj = train
    left, right, link = _partners(terms)
    kt = .60 * _anion_prior() + .32 * _corr(terms[4]) + .08 * np.eye(_T)
    out = np.zeros(len(t))
    for site, other, old, oldother, partner in (
            (i, j, ti, tj, right), (j, i, tj, ti, left)):
        qgroups = _grouped(site)
        groups = _grouped(old)
        for k in range(_D):
            u = qgroups[k]
            v = groups[k]
            if len(u) and len(v):
                m = _local(z[u], tz[v], t[u], tt[v], kt)
                m *= .72 + .28 * partner[other[u, None], oldother[v][None, :]]
                out[u] += m @ alpha[v]
    return out

def _noise(alpha):
    rms = np.sqrt(np.mean(alpha * alpha) + 1.e-20)
    tail = np.maximum(np.abs(alpha) / rms - 1.45, 0.)
    return .048 + .125 * np.minimum(tail, 5.)

def fit(X, y):
    idx, a, geo = _parse(X)
    n = len(y)
    count = _grid(idx, np.ones(n))
    inv = _inverse(count)
    my = _main(idx, inv, y)
    ml = _main(idx, inv, a)
    ry = y - _evalmain(idx, my)
    rl = a - _evalmain(idx, ml)
    z, f = _features(idx, a, geo, my, ml)
    code = _codes(idx)
    elastic = _elastic(idx, z, my)
    et = elastic.T

    def project(x):
        return x - _evalmain(idx, _main(idx, inv, x))

    fp = np.empty_like(f)
    for k in range(f.shape[1]):
        fp[:, k] = project(f[:, k])
    ff = fp.T @ fp
    eye = np.eye(len(ff))
    adjust = np.linalg.solve(ff + 1.8 * eye, fp.T @ ry)
    raw = ry - .32 * (fp @ adjust)
    cp = _cation_prior(my, ml)
    terms = _terms(idx, count, raw, rl, cp)
    geometry = _geometry_blocks(idx, z, terms[4])
    blocks = _blocks(geometry, terms)
    ep = _elastic_prior(terms)

    def kernel(x):
        g = np.bincount(code, weights=x, minlength=_T * _D * _D)
        g = g.reshape(_T, _D, _D)
        out = _chem(g, terms).ravel()[code]
        out += elastic @ _elastic_coeff(et @ x, ep)
        for ix, mat in blocks:
            out[ix] += mat @ x[ix]
        return out

    fchol = np.linalg.cholesky(ff + .55 * eye)
    pre = solve_triangular(fchol, fp.T, lower=True,
                           check_finite=False).T.copy()

    def precondition(x):
        return x - pre @ (pre.T @ x)

    preop = LinearOperator((n, n), matvec=precondition, dtype=float)

    def solve(noise, initial, steps):
        def mv(x):
            v = project(x)
            b = kernel(v)
            b += fp @ (fp.T @ v)
            b += noise * v
            return project(b) + .5 * (x - v)

        op = LinearOperator((n, n), matvec=mv, dtype=float)
        sol, info = minres(op, ry, x0=initial, tol=2.e-10,
                           maxiter=steps, M=preop, check=False)
        return project(sol)

    alpha = solve(np.full(n, .048), None, 106)
    noise = _noise(alpha)
    observed = _grid(idx, raw) / np.maximum(count, 1.)
    for steps in (83, 84, 118):
        estimate = _chem(_grid(idx, alpha), terms)
        terms = _refine(terms, estimate, observed, count, cp)
        blocks = _blocks(geometry, terms)
        ep = _elastic_prior(terms)
        alpha = solve(noise, alpha, steps)
        if steps == 83:
            adjusted = alpha * (1. + (noise - .048) / .38)
            noise = .73 * noise + .27 * _noise(adjusted)
    w = f.T @ alpha
    intercept = _main(idx, inv, y - kernel(alpha) - f @ w)
    return (my, ml, terms, alpha, w, intercept), (idx, z), int(n)

def predict(state, X):
    params, buffers, retained_rows = state
    my, ml, terms, alpha, w, intercept = params
    train, tz = buffers
    if len(X) == 0:
        return np.empty(0, dtype=float)
    idx, a, geo = _parse(X)
    z, f = _features(idx, a, geo, my, ml)
    chem = _chem(_grid(train, alpha), terms)
    y = _evalmain(idx, intercept) + chem[idx] + f @ w
    weights = _elastic_coeff(_elastic(train, tz, my).T @ alpha,
                             _elastic_prior(terms))
    y += _elastic(idx, z, my) @ weights
    y += _local_predict(idx, z, train, tz, alpha, terms)
    return y
