import numpy as np

def _contrast(n):
    i = np.arange(n)[:, None]
    j = np.arange(1, n)[None, :]
    return ((i < j) * 1.0 - (i == j) * j) / np.sqrt(j * (j + 1.0))

def _factor(n, i):
    return _contrast(n)[i] * np.sqrt(n / (n - 1.0))

def _cross(x, y):
    return (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)

def _tensor(a, b):
    t = a[:, None, :, None] * b[None, :, None, :]
    return t.reshape(len(a) * len(b), len(a) * len(b))

def _unit(s):
    return s / max(np.trace(s) / len(s), 1.e-12)

def _transform(y):
    t = np.clip(y, 0.0, 100.0)
    return 2.55 * np.log((t + 3.5) * 103.5 / ((103.5 - t) * 3.5))

def _response(z, variance):
    t = z / 5.1 - .5 * np.log(103.5 / 3.5)
    s = np.sqrt(3.0 * variance) / 5.1
    return 50.0 + (53.5 / 6.0) * (4.0 * np.tanh(t) + np.tanh(t + s) + np.tanh(t - s))

def _activity(z):
    t = z / 5.1 - .5 * np.log(103.5 / 3.5)
    y = 50.0 + 53.5 * np.tanh(t)
    return np.sqrt(np.maximum(y, 0.0) + 3.0) - np.sqrt(3.0)

def _scale(u):
    v = _activity(u)
    return .62 + .325 * v / (1.0 + .031 * v * v)

def fit(X, y):
    nl, na, nb, nh = [len(v) for v in LEVELS]
    m = nl * nb * nh
    k = na - 1
    nk = nb * k
    q = _contrast(na)
    ia = np.eye(na)
    ik = np.eye(k)
    ib = np.eye(nb)
    row = (X[:, 0] * nb + X[:, 2]) * nh + X[:, 3]
    key = row * na + X[:, 1]
    z = _transform(y)
    n = np.bincount(key, minlength=m * na).reshape(m, na)
    obs = n > 0
    data = np.bincount(key, weights=z, minlength=m * na).reshape(m, na)
    data = data / np.maximum(n, 1)
    nr = obs.sum(1)
    u = data.sum(1) / np.maximum(nr, 1)
    u = np.where(nr > 0, u, np.mean(z))
    rid = np.arange(m)
    bi = (rid // nh) % nb
    l = _factor(nl, rid // (nh * nb))
    b = _factor(nb, bi)
    h = rid % nh
    hal = _factor(3, h // 5)
    ring = _factor(5, h % 5)
    hr = _cross(hal, ring)
    ones = np.ones((m, 1))
    bc = np.concatenate((ones, b), axis=1)
    init = (data - u[:, None]) * obs / _scale(u)[:, None]
    v = max(np.sum(init * init) / max(np.sum(nr - (nr > 0)), 1), 1.e-6)
    noise = np.full((nb, na), 0.45 * v)
    axes = np.zeros((nb, na, 5))
    hetero = np.ones(m)
    gain = np.ones(m)
    stretch = np.ones((m, na))
    sizes = [1, 1, nl - 1, nl - 1, 2, 4, 8, 1]
    priors = [(1.0, .11), (.07, .024), (.055, .045), (.014, .015),
              (.055, .020), (.055, .030), (.032, .022), (.018, .010)]
    rowcov = []
    colcov = []
    for size, pair in zip(sizes, priors):
        c = np.diag(np.array([pair[0], pair[1], pair[1]]) * v)
        rowcov.append(np.eye(size))
        colcov.append(_tensor(c, ik))
    observed_pairs = obs[:, :, None] & obs[:, None, :]
    missing_diag = ia[None, :, :] * (~obs)[:, :, None]
    for it in range(8):
        scale = _scale(u)
        a = np.clip((_activity(u)[:, None] - 3.6) / 2.4, -1.6, 2.0)
        templates = [ones, a, l, a * l, hal, ring, hr, a * a - .7]
        blocks = [_cross(t, bc) for t in templates]
        x = np.concatenate(blocks, axis=1) * gain[:, None]
        p = x.shape[1]
        xx = _cross(x, x)
        raw = (data - u[:, None]) * obs / scale[:, None]
        latent = axes @ axes.transpose(0, 2, 1)
        d = latent + ia[None, :, :] * noise[:, :, None]
        extra = (stretch - 1.0) * noise[bi]
        dd = d[bi] + ia[None, :, :] * extra[:, :, None]
        inv = np.linalg.inv(dd * observed_pairs + missing_diag)
        inv = inv * observed_pairs
        sums = np.sum(inv, axis=2)
        weights = sums / np.maximum(np.sum(sums, axis=1)[:, None], 1.e-12)
        w = inv - sums[:, :, None] * weights[:, None, :]
        w = .5 * (w + w.transpose(0, 2, 1))
        small = (q.T @ w @ q) / hetero[:, None, None]
        precision = (xx.T @ small.reshape(m, k * k)).reshape(p, p, k, k)
        precision = precision.transpose(0, 2, 1, 3).reshape(p * k, p * k)
        start = 0
        for rc, ac in zip(rowcov, colcov):
            stop = start + len(rc) * nk
            precision[start:stop, start:stop] += _tensor(np.linalg.inv(rc), np.linalg.inv(ac))
            start = stop
        cov = np.linalg.inv(precision)
        cov = .5 * (cov + cov.T)
        wy = (w @ raw[:, :, None])[:, :, 0]
        rhs = x.T @ ((wy @ q) / hetero[:, None])
        beta = (cov @ rhs.ravel()).reshape(p, k)
        coef = beta @ q.T
        cv = cov.reshape(p, k, p, k).transpose(0, 2, 1, 3)
        vb = q @ (xx @ cv.reshape(p * p, k * k)).reshape(m, k, k) @ q.T
        fitted = x @ coef
        res = raw - fitted
        wr = (w @ res[:, :, None])[:, :, 0]
        base = u + scale * np.sum(weights * res, axis=1)
        if it == 7:
            break
        wvw = w @ vb @ w
        update = (wr[:, :, None] * wr[:, None, :] + wvw) / hetero[:, None, None] - w
        update = update.reshape(nl, nb, nh, na, na).mean(axis=(0, 2))
        moment = d + d @ update @ d
        moment = .5 * (moment + moment.transpose(0, 2, 1))
        moment = .60 * moment + .40 * np.mean(moment, axis=0, keepdims=True)
        wd = np.diagonal(w, axis1=1, axis2=2)
        vd = np.diagonal(wvw, axis1=1, axis2=2)
        innovation = (wr * wr + vd) / hetero[:, None] - wd
        e2 = stretch + noise[bi] * stretch * stretch * innovation
        inflation = np.clip((5.0 + e2) / 6.0, 1.0, 16.0)
        if it >= 1:
            stretch = np.where(obs, .25 * stretch + .75 * inflation, 1.0)
        diag = np.maximum(np.diagonal(moment, axis1=1, axis2=2), .018 * v)
        std = np.sqrt(.90 * diag + .10 * np.mean(diag, axis=1, keepdims=True))
        correlation = moment / (std[:, :, None] * std[:, None, :])
        eig, vec = np.linalg.eigh(correlation)
        bulk = np.mean(eig[:, :-5], axis=1, keepdims=True)
        strength = .94 * np.maximum(eig[:, -5:] - bulk - .14, 0.0)
        axes = std[:, :, None] * vec[:, :, -5:] * np.sqrt(strength)[:, None, :]
        axes -= np.mean(axes, axis=1, keepdims=True)
        independent = np.maximum(diag - np.sum(axes * axes, axis=2), .16 * diag)
        noise = .87 * independent + .13 * np.mean(independent, axis=1, keepdims=True)
        noise = np.maximum(noise, .009 * v)
        pooled_d = np.mean(axes @ axes.transpose(0, 2, 1), axis=0)
        pooled_d += np.diag(np.mean(noise, axis=0))
        shape_d = _unit(q.T @ pooled_d @ q)
        rowsecond = (beta @ beta.T + np.trace(cv, axis1=2, axis2=3)) / k
        newrows = []
        roots = []
        shapes = []
        pool = 5.0 * ik + 5.0 * shape_d
        joint = 3.0 * np.eye(nk)
        start = 0
        for j, size in enumerate(sizes):
            stop = start + size * nb
            cr = rowsecond[start:stop, start:stop].reshape(size, nb, size, nb)
            kb = np.trace(cr, axis1=0, axis2=2) / size
            main = max(kb[0, 0], 1.e-5 * v)
            interaction = max((kb[1, 1] + kb[2, 2]) * .5, 1.e-5 * v)
            if j == 0:
                main = max(main, .30 * v)
            canonical = np.diag(np.array([main, interaction, interaction]))
            mix = .73 if size > 1 else .48
            kb = mix * kb + (1.0 - mix) * canonical
            kb = .5 * (kb + kb.T) + ib * (1.e-7 * v)
            ke, ku = np.linalg.eigh(kb)
            root = (ku * np.sqrt(ke)[None, :]) @ ku.T
            white = (ku / np.sqrt(ke)[None, :]) @ ku.T
            roots.append(_tensor(root, ik))
            kg = np.sum(cr * np.linalg.inv(kb)[None, :, None, :], axis=(1, 3))
            kg = .62 * np.eye(size) + .38 * _unit(kg)
            newrows.append(kg)
            ix = np.arange(start, stop, nb)
            ix2 = np.concatenate((ix + 1, ix + 2))
            s0 = beta[ix].T @ beta[ix] + np.sum(cv[ix, ix], axis=0)
            s1 = beta[ix2].T @ beta[ix2] + np.sum(cv[ix2, ix2], axis=0)
            s0 = _unit(s0)
            s1 = _unit(s1)
            shapes.append((s0 + 2.0 * s1) / 3.0)
            pool += min(size, 5) * s0 + min(2 * size, 5) * s1
            bt = beta[start:stop].reshape(size, nk)
            sub = cov[start * k:stop * k, start * k:stop * k]
            sub = sub.reshape(size, nk, size, nk)
            second = (bt.T @ bt + np.trace(sub, axis1=0, axis2=2)) / size
            whitener = _tensor(white, ik)
            joint += min(size, 5) * _unit(whitener @ second @ whitener)
            start = stop
        pool = _unit(pool)
        joint = _unit(joint)
        rowcov = newrows
        colcov = []
        for j, s in enumerate(shapes):
            shape = .18 * ik + .22 * shape_d + .51 * pool + .09 * s
            if j == 0:
                shape = .48 * ik + .42 * pool + .10 * s
            fullshape = .90 * _tensor(ib, shape) + .10 * joint
            ac = roots[j] @ fullshape @ roots[j]
            colcov.append(.5 * (ac + ac.T))
        trace_v = np.sum(w * vb, axis=(1, 2))
        err = np.sum(res * wr, axis=1) + trace_v
        hnew = (7.0 + err) / (7.0 + np.maximum(nr - 1, 0))
        if it >= 1:
            numer = np.sum(fitted * wy, axis=1) / (hetero * gain)
            denom = np.sum(fitted * (wy - wr), axis=1) + trace_v
            denom /= hetero * gain * gain
            prior_gain = (np.sum(gain.reshape(nl * nb, nh), axis=1) + 10.0) / (nh + 10.0)
            target = (numer + 10.0 * prior_gain[rid // nh]) / (denom + 10.0)
            gain = .35 * gain + .65 * np.clip(target, .35, 2.2)
        hetero = np.clip(.25 * hetero + .75 * hnew, .12, 5.0)
        u = np.clip(.25 * u + .75 * base, 0.0, 18.0)
    score = (wr[:, None, :] @ axes[bi])[:, 0, :]
    smoother = weights[:, None, :] + latent[bi] @ w
    remain = ia[None, :, :] - smoother
    vh = vb + hetero[:, None, None] * latent[bi]
    variance = np.sum((remain @ vh) * remain, axis=2)
    prop = ((smoother * smoother) @ (stretch * noise[bi])[:, :, None])[:, :, 0]
    variance += hetero[:, None] * (noise[bi] + prop)
    variance = np.maximum(variance, 0.0) * scale[:, None] ** 2
    local = (axes[bi] @ score[:, :, None])[:, :, 0]
    mu = base[:, None] + scale[:, None] * (fitted + local)
    yf = _response(mu, variance)
    err = y - np.clip(yf[row, X[:, 1]], 0.0, 100.0)
    activity = np.clip(_activity(base) / 4.0, 0.0, 1.5)
    wt = activity[row]
    num = np.bincount(X[:, 2], weights=err * wt, minlength=nb)
    den = np.bincount(X[:, 2], weights=wt * wt, minlength=nb)
    common = np.sum(num) / (np.sum(den) + 100.0)
    shift = np.clip((num + 180.0 * common) / (den + 180.0), -3.0, 3.0)
    adjustment = activity * shift[bi]
    learned = (base, scale, x, coef, score, axes, variance, adjustment)
    return (learned, (nb, nh), 0)

def predict(state, X):
    learned, dims, count = state
    base, scale, x, coef, score, axes, variance, adjustment = learned
    nb, nh = dims
    i = (X[:, 0] * nb + X[:, 2]) * nh + X[:, 3]
    a = X[:, 1]
    fixed = np.sum(x[i] * coef.T[a], axis=1)
    local = np.sum(score[i] * axes[X[:, 2], a], axis=1)
    mu = base[i] + scale[i] * (fixed + local)
    return np.clip(_response(mu, variance[i, a]) + adjustment[i], 0.0, 100.0)
