import numpy as np

def _elements():
    z = np.arange(104)
    r = np.searchsorted([2, 10, 18, 36, 54, 86, 118], z)
    j = z - np.array([0, 2, 10, 18, 36, 54, 86])[r]
    f = (r >= 5) & (j >= 3) & (j <= 17)
    g = np.where((r <= 2) & (j > 2), j + 10, j)
    g = np.where((r >= 5) & (j > 17), j - 14, g)
    g = np.where(f, 3, g)
    g[2] = 18
    group = np.eye(19)[g, 1:]
    period = np.eye(7)[r]
    val = np.where(g > 12, g - 10, g)
    p = np.maximum(g - 12, 0)
    d = np.clip(g - 2, 0, 10)
    cap = np.minimum(val, np.where(g > 12, 8, 12) - val)
    chem = np.column_stack((
        r, g, val, cap, p, d, np.minimum(d, 10-d),
        (g <= 2), (g > 12), (g >= 15), f,
        (g >= 3) & (g <= 12) & ~f,
        val / (r + 1.), p / (r + 1.),
        np.sqrt(z), np.maximum(0, g - 14) / (r + 1.)
    )).astype(float)
    return group, period, chem

def _geo(x):
    v = np.log(np.maximum(x['v'], .2) / 18.)
    d = np.maximum(x['d'], .15)
    l = np.log(d / 2.6)
    q = np.column_stack((v / 3., l[:, 0], l[:, :4].mean(1),
                         l[:, 4:8].mean(1), l[:, 8:].mean(1)))
    return v, d, l, q

def _features(x, prof, basis, chem):
    c = x['c']
    v, d, l, q = _geo(x)
    atoms = np.column_stack((chem, prof))
    mean = c @ atoms
    sd = np.sqrt(np.maximum(0., c @ (atoms*atoms) - mean*mean))
    b = mean[:, -7:]
    t = np.column_stack((q, q - b[:, :5], b,
                         v / 3. - l[:, 0], l[:, 5] - l[:, 0],
                         sd[:, -2:]))
    p = np.column_stack((mean, sd, np.sum(c*c, 1),
                         -np.sum(c*np.log(np.maximum(c, 1.e-12)), 1)))
    a = (c @ basis)*1.22
    s = .055*np.arcsinh(x['s'] / (.055*d))
    lo = np.log(d / np.maximum(.15, x['lo']))
    hi = np.log(np.maximum(.15, x['hi']) / d)
    gap = np.diff(l, axis=1)
    dr = l - l[:, :1]
    g = np.column_stack((l - v[:, None]/3., s,
                         lo.reshape(len(c), 8, 2).mean(2),
                         hi.reshape(len(c), 8, 2).mean(2),
                         gap,
                         np.log(np.exp(-6.*dr).sum(1)),
                         np.log(np.exp(-14.*dr).sum(1)),
                         np.max(gap, 1), np.mean(s, 1),
                         np.mean(hi-lo, 1)))
    return a, p, t, g

def _scale(f, stats):
    z = [f[0]]
    for i, h in enumerate(f[1:]):
        m, w = stats[2*i:2*i+2]
        z.append(np.clip((h-m)*w, -3.7, 3.7) / np.sqrt(h.shape[1]))
    return tuple(np.ascontiguousarray(h) for h in z)

def _weights():
    return np.array([.56, .42, .31, .36, .29, .26, .26, .24, .23, .26])

def _env(f):
    t = f[2]*np.sqrt(21.)
    g = f[3]*np.sqrt(68.)
    return np.column_stack((
        t[:, 5], t[:, 17], g[:, 16:20].mean(1),
        g[:, 63:65].mean(1), g[:, 65], t[:, 7],
        g[:, 4:8].mean(1), g[:, 8:13].mean(1),
        g[:, 67], f[1][:, 15]*np.sqrt(48.)
    ))*_weights()

def _blocks(f):
    c, p, t, g = f
    a = (.85*c, .65*p, .8*t[:, :5], .8*t[:, 5:10],
         .8*t[:, 10:], .7*g[:, :16], .7*g[:, 16:48], .7*g[:, 48:])
    return a + tuple(c*v[:, None] for v in _env(f).T)

def _pressure(f, coef, frac, basis):
    j = 0
    h = []
    for a in _blocks(f):
        k = j + a.shape[1]
        h.append(a @ coef[j:k])
        j = k
    c, p, a, b, d, r, u, l = h[:8]
    t = a+b+d
    g = r+u+l
    interactions = np.column_stack(h[8:])
    env = interactions.sum(1)
    correction = t+g+env
    slopes = 1.22*(basis @ coef[-1040:].reshape(10, 104).T)*_weights()
    prop = np.column_stack((1.22*.85*(basis @ coef[:104]), slopes[:, :5]))
    spread = np.sqrt(np.maximum(0., frac @ (prop*prop) - (frac @ prop)**2))
    return np.column_stack((
        c+p, p, t, g, env, correction, c+p+correction,
        f[2][:, 5]*np.sqrt(21.), a+b, d, r+l, u,
        f[2][:, 17]*np.sqrt(21.), a+b+g+env,
        interactions, frac @ slopes, spread
    ))

def _augment(f, h, m, w):
    z = np.clip((h-m)*w, -3.8, 3.8) / np.sqrt(29.)
    return f + (np.ascontiguousarray(z),)

def _pair(a, b):
    h = a @ b.T
    d = np.einsum('ij,ij->i', a, a)[:, None] - 2.*h
    d += np.einsum('ij,ij->i', b, b)[None, :]
    np.maximum(d, 0., out=d)
    return h, d

def _matern(d):
    np.sqrt(d, out=d)
    return (1.+d)*np.exp(-d)

def _kernel(u, w):
    c, dc = _pair(u[0], w[0])
    p, dp = _pair(u[1], w[1])
    t, dt = _pair(u[2], w[2])
    g, dg = _pair(u[3], w[3])
    z, dz = _pair(u[4], w[4])
    k = .6 + .62*c + .34*p + .42*t + .09*g + .095*z
    k += .64*_matern(.92*dp + .78*dt + .32*dg + .90*dz)
    k += (.09 + .55*c + .16*c*c)*_matern(
        .39*dp + .96*dt + .37*dg + .71*dz)
    k += .14*_matern(.41*dc + 1.04*dp + 1.8*dt + 3.*dg + .89*dz)
    k += (.21 + .215*c)*np.exp(-.60*dz - .10*dp - .09*dt)
    a = 1. + .34*u[2][:, :1] + .13*u[2][:, 17:18]
    b = 1. + .34*w[2][:, 0] + .13*w[2][:, 17]
    amp = a*b
    k += (.096 + .16*c + .037*p + .025*t + .018*z)*amp*_matern(25.*dg)
    k += (.068 + .088*c)*amp*np.exp(-72.*dg - .34*dp - .21*dz)
    k += c*(.052*t + .054*z + .19*(_env(u) @ _env(w).T))
    return k

def _slice(f, i, j):
    return tuple(h[i:j] for h in f)

def _factor(f):
    n = len(f[0])
    L = np.empty((n, n), np.float32)
    for i in range(0, n, 288):
        j = min(i+288, n)
        h = _kernel(_slice(f, i, n), _slice(f, i, j))
        if i:
            h -= L[i:, :i] @ L[i:j, :i].T
        a = h[:j-i].astype(float)
        a = .5*(a+a.T)
        a.flat[::len(a)+1] += .083
        r = np.linalg.inv(np.linalg.cholesky(a)).astype(np.float32)
        L[i:j, i:j] = r
        if j < n:
            L[j:, i:j] = h[j-i:] @ r.T
    return L

def _forward(L, b):
    n = len(L)
    u = np.array(b, dtype=np.float32, copy=True)
    for i in range(0, n, 288):
        j = min(i+288, n)
        if i:
            u[i:j] -= L[i:j, :i] @ u[:i]
        u[i:j] = L[i:j, i:j] @ u[i:j]
    return u

def _back(L, b):
    n = len(L)
    u = np.array(b, dtype=np.float32, copy=True)
    for i in reversed(range(0, n, 288)):
        j = min(i+288, n)
        if j < n:
            u[i:j] -= L[j:, i:j].T @ u[j:]
        u[i:j] = L[i:j, i:j].T @ u[i:j]
    return u

def fit(x, y):
    group, period, chem = _elements()
    c = x['c']
    n = len(c)
    v, d, l, q = _geo(x)
    target = y + 1.35*v/np.log(10.)
    bias = target.mean()
    mapping = np.column_stack((np.eye(104), .65*group, .42*period,
                               1.5*np.ones(104)))
    a = c @ mapping
    response = np.column_stack((q, y-1.9, target-bias))
    prof = mapping @ np.linalg.solve(a.T @ a + 2.7*np.eye(a.shape[1]),
                                     a.T @ response)
    basis = np.linalg.cholesky(np.eye(104) + .63**2*(group @ group.T)
                               + .36**2*(period @ period.T))
    raw = _features(x, prof, basis, chem)
    stats = []
    for h, floor in zip(raw[1:], (.025, .009, .014)):
        stats.extend((h.mean(0), 1./np.maximum(floor, h.std(0))))
    f = _scale(raw, stats)
    a = np.column_stack(_blocks(f))
    coef = np.linalg.solve(a.T @ a + 9.*np.eye(a.shape[1]),
                           a.T @ (target-bias))
    h = _pressure(f, coef, c, basis)
    m = h.mean(0)
    w = 1./np.maximum(.020, h.std(0))
    w[-6:] *= .72
    f = _augment(f, h, m, w)
    L = _factor(tuple(h.astype(np.float32) for h in f))
    alpha = _back(L, _forward(L, target-bias)).astype(float)
    count = min(250, n//31)
    if count:
        idx = np.argsort(np.abs(alpha))[-count:]
        th = max(.30, np.abs(alpha[idx[0]]))
        idx = idx[np.abs(alpha[idx]) > th]
        if len(idx):
            e = np.zeros((n, len(idx)), np.float32)
            e[idx, np.arange(len(idx))] = 1.
            u = _forward(L, e)
            delta = alpha[idx] - np.clip(alpha[idx], -th, th)
            correction = np.linalg.solve(u.T @ u + .35*np.eye(len(idx)),
                                         delta)
            alpha -= _back(L, u @ correction.astype(np.float32))
    buffers = (basis, chem) + tuple(stats) + (m, w) + f
    return (alpha, prof, bias, coef), buffers

def predict(x, state):
    (alpha, prof, bias, coef), buf = state
    raw = _features(x, prof, *buf[:2])
    f = _scale(raw, buf[2:8])
    h = _pressure(f, coef, x['c'], buf[0])
    f = _augment(f, h, *buf[8:10])
    train = buf[10:]
    n = len(x['v'])
    out = np.empty(n)
    for i in range(0, n, 128):
        j = min(i+128, n)
        k = _kernel(_slice(f, i, j), train)
        out[i:j] = np.einsum('ij,j->i', k, alpha)
    return out + bias - 1.35*np.log10(np.maximum(x['v'], .2)/18.)
