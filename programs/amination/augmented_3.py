import numpy as np

def _contexts(X):
    return (X[:, 0] * len(LEVELS[2]) + X[:, 2]) * len(LEVELS[3]) + X[:, 3]

def _codes(labels):
    levels = []
    for s in labels:
        if s not in levels:
            levels.append(s)
    return np.array([levels.index(s) for s in labels], dtype=np.int64)

def _design():
    nl, _, nb, nh = map(len, LEVELS)
    j = np.arange(nl * nb * nh)
    hal = _codes([s[0] for s in LEVELS[3]])
    ring = _codes([s[2:] if s[0] == 'I' else s[3:] for s in LEVELS[3]])
    axes = (j // (nb * nh), (j // nh) % nb, hal[j % nh], ring[j % nh])
    code = np.zeros((len(j), len(j)), dtype=np.int32)
    tab = np.ones((16, 16))
    k = np.arange(16)
    for t, axis in enumerate(axes):
        code += (1 << t) * (axis[:, None] == axis[None, :])
        dim = len(np.unique(axis))
        match = ((k >> t) & 1)[:, None]
        contrast = ((k >> t) & 1)[None, :]
        tab *= np.where(contrast, match - 1. / dim, 1. / dim)
    proj = tab[code].transpose(2, 0, 1).copy()
    rank = np.trace(proj, axis1=1, axis2=2)
    return axes, code, tab, proj, rank

def _shape(C, P, shrink=0.06):
    C = P @ ((C + C.T) * 0.5) @ P
    v, U = np.linalg.eigh(C)
    D = (U * np.maximum(v, 0.)) @ U.T
    size = np.trace(D) / np.trace(P)
    if size < 1e-12:
        return P.copy()
    return (1. - shrink) * D / size + shrink * P

def _inverse(M):
    if len(M) < 480:
        return np.linalg.inv(M)
    h = len(M) // 2
    A = _inverse(M[:h, :h])
    B = M[:h, h:]
    W = A @ B
    D = _inverse(M[h:, h:] - B.T @ W)
    C = -(W @ D)
    out = np.empty_like(M)
    out[:h, :h] = A - C @ W.T
    out[:h, h:] = C
    out[h:, :h] = C.T
    out[h:, h:] = D
    return out

def _lower_inverse(L):
    if len(L) < 240:
        L[:] = np.linalg.inv(L)
        return
    h = len(L) // 2
    _lower_inverse(L[:h, :h])
    _lower_inverse(L[h:, h:])
    L[h:, :h] = -(L[h:, h:] @ L[h:, :h]) @ L[:h, :h]

def _positive_solve(K, y, diagonal):
    L = np.linalg.cholesky(K)
    if diagonal:
        _lower_inverse(L)
        return L.T @ (L @ y), np.einsum('ij,ij->j', L, L)
    n = len(y)
    z = y.copy()
    for i in range(0, n, 192):
        j = min(i + 192, n)
        z[i:j] = np.linalg.solve(L[i:j, i:j], z[i:j] - L[i:j, :i] @ z[:i])
    for j in range(n, 0, -192):
        i = max(j - 192, 0)
        z[i:j] = np.linalg.solve(L[i:j, i:j].T, z[i:j] - L[j:, i:j].T @ z[j:])
    return z, ()

def _variability(alpha, precision, rr, aa, axes, noise):
    v = 0.66 * noise
    h = v * precision
    e = np.minimum(v * alpha ** 2, 12. * h)
    u = e - h * e.sum() / max(h.sum(), 1e-12)
    levels = [aa] + [axis[rr] for axis in axes]
    levels.append(axes[1][rr] * len(LEVELS[1]) + aa)
    z = np.zeros(len(aa))
    for g, w, penalty in zip(levels, (0.58, 0.48, 0.44, 0.46, 0.44, 0.40),
                              (12., 20., 20., 20., 20., 16.)):
        num = np.bincount(g, weights=u)
        den = np.bincount(g, weights=h * h) + penalty
        z += w * (num / den)[g]
    return v * np.expm1(np.clip(z - z.mean(), -0.8, 0.9))

def _activity(m, base, Z, P, shape):
    m = (m - m.mean()) / max(m.std(), 1e-6)
    b = np.eye(len(LEVELS[2]))[base]
    H = np.column_stack((m, m * m, m[:, None] * (b - b.mean(axis=0))))
    H -= H.mean(axis=0)
    G = H @ np.linalg.solve(H.T @ H + 2. * np.eye(H.shape[1]), H.T)
    T = Z.T @ G @ Z / max(np.trace(G), 1.)
    s = np.trace(T) / (len(P) - 1)
    C = 0.18 * T + 0.26 * s * (P + shape)
    return 0.5 * (G + G.T), 0.5 * (C + C.T)

def _initial(Y, obs, P, J):
    n, d = Y.shape
    D = P.copy()
    pairs = obs[:, :, None] * obs[:, None, :]
    missing = np.eye(d)[None, :, :] * (1. - obs[:, :, None])
    for _ in range(10):
        S = D + 500. * J
        gain = (S * obs[:, None, :]) @ np.linalg.inv(pairs * S + missing)
        means = (gain @ Y[:, :, None])[:, :, 0] @ P
        D = P @ (means.T @ means / n + S - gain.mean(axis=0) @ S) @ P
        D = 0.49 * (D + D.T) + (0.02 * np.trace(D) / (d - 1) + 1e-7) * P
    return D

def _update(Z, correction, proj, rank, P, noise, shape0):
    d = len(P)
    p = d - 1
    E = (Z.T @ (proj @ Z) + correction) / rank[:, None, None]
    E = 0.5 * (E + E.transpose(0, 2, 1))
    variance = np.trace(E, axis1=1, axis2=2) / p
    w = rank / np.maximum(variance + noise, 1e-8) ** 0.55
    pool = (w @ E.reshape(16, -1)).reshape(d, d)
    common = _shape(pool / w.sum() - noise * P, P)
    common = 0.25 * shape0 + 0.75 * common
    strength = np.maximum(variance - noise, 0.08 * noise)
    target = noise * P + strength[:, None, None] * common
    mix = (0.52 * rank / (rank + 12.))[:, None, None]
    return P @ ((1. - mix) * target + mix * E) @ P

def _moments(Y, obs, P, J, code, tab, proj, rank, r, a):
    n, d = Y.shape
    p = d - 1
    D = _initial(Y, obs, P, J)
    weight = p / np.maximum(obs.sum(axis=1) - 1., 1.)
    Z = Y * weight[:, None]
    cross = Z @ Z.T / p
    ii = np.arange(n)
    cross[ii, ii] /= weight
    moment = (proj.reshape(16, -1) @ cross.ravel()) / rank
    total = max(np.trace(D) / p, 1e-7)
    eig = np.linalg.eigvalsh(D)
    noise = np.clip(0.83 * eig[3:11].mean(), 0.04 * total, 0.65 * total)
    shape0 = _shape(D - noise * P, P)
    strength = np.maximum(moment - noise, 0.15 * noise)
    S = noise * P + strength[:, None, None] * shape0
    ai = a.astype(np.int32)
    index = (code[r[:, None], r[None, :]] * (d * d)
             + ai[:, None] * d + ai[None, :])
    completed = Y.copy()
    covariance = np.zeros((0, 0))
    correction = np.zeros((16, d, d))
    for _ in range(3):
        Q = np.linalg.inv(S + J) - J + 1e-5 * J
        Q = 0.5 * (Q + Q.transpose(0, 2, 1))
        action = ((proj @ Y) @ Q).sum(axis=0)
        if len(r):
            pattern = tab @ Q.reshape(16, -1)
            covariance = _inverse(pattern.ravel()[index])
            completed[r, a] = -(covariance @ action[r, a])
            sums = np.bincount(index.ravel(), weights=covariance.ravel(),
                               minlength=16 * d * d).reshape(16, -1)
            correction = P @ (tab.T @ sums).reshape(16, d, d) @ P
        Z = completed @ P
        S = _update(Z, correction, proj, rank, P, noise, shape0)
    return S, noise, Z, covariance, correction, shape0

def _factor_design(t, axes, code, tab, proj, rank, P, covariance, r, a):
    n, d = len(code), len(P)
    axis = axes[t]
    dim = len(np.unique(axis))
    width = dim * d
    bit = 1 << t
    sub = np.array([i for i in range(16) if not (i & bit)])
    key = np.zeros(n, dtype=np.int64)
    for k, v in enumerate(axes):
        if k != t:
            key = key * len(np.unique(v)) + v
    order = np.argsort(key * dim + axis).reshape(-1, dim)
    first = order[:, 0]
    env = proj[sub][:, first[:, None], first[None, :]] * dim
    lookup = tab[:, sub] * dim
    H = np.ones((dim, dim)) / dim
    A = np.kron(H, P)
    B = np.kron(np.eye(dim) - H, P)
    R = A + B
    correction = np.zeros((8, width, width))
    if len(r):
        q = (axis[r] * d + a).astype(np.int32)
        idx = (code[r[:, None], r[None, :]] * (width * width)
               + q[:, None] * width + q[None, :])
        sums = np.bincount(idx.ravel(), weights=covariance.ravel(),
                           minlength=16 * width * width).reshape(16, -1)
        correction = R @ (lookup.T @ sums).reshape(8, width, width) @ R
    return (sub, bit, rank[sub], A, B, R, correction,
            lookup[sub], env, order, key, axis)

def _factor(design, S, noise, Z, reliability):
    sub, bit, degrees, A, B, R, correction = design[:7]
    env, order = design[8:10]
    dim = order.shape[1]
    width = len(R)
    p = Z.shape[1] - 1
    values = Z[order].reshape(-1, width)
    E = (values.T @ (env @ values) + reliability * correction)
    E /= degrees[:, None, None]
    E = 0.5 * (E + E.transpose(0, 2, 1))
    floor = 0.88 * noise
    variance = np.trace(S, axis1=1, axis2=2) / p
    q0 = np.maximum(variance[sub] - floor, 0.20 * noise)
    q1 = np.maximum(variance[sub + bit] - floor, 0.20 * noise)
    normalize = (A / np.sqrt(q0[:, None, None])
                 + B / np.sqrt(q1[:, None, None]))
    standardized = normalize @ (E - floor * R) @ normalize
    strength = 2. * q0 * q1 / (q0 + q1)
    w = degrees * (strength / (strength + noise)) ** 1.5
    pooled = (w @ standardized.reshape(8, -1)).reshape(width, width) / w.sum()
    shared = _shape(pooled, R, 0.04)
    va = max(np.sum(A * shared) / p, 1e-6)
    vb = max(np.sum(B * shared) / (p * (dim - 1)), 1e-6)
    scale = (np.sqrt(q0[:, None, None] / va) * A
             + np.sqrt(q1[:, None, None] / vb) * B)
    joint = floor * R + scale @ shared @ scale
    local = (0.23 * degrees / (degrees + 8.))[:, None, None]
    cov = (1. - local) * joint + local * E
    return 0.5 * (cov + cov.transpose(0, 2, 1))

def _indices(rr, aa, code, designs, d):
    indices = []
    for t, design in enumerate(designs):
        axis = design[11]
        width = len(design[5])
        pos = (axis[rr] * d + aa).astype(np.int32)
        dtype = np.uint16 if 8 * width * width <= 65536 else np.int32
        idx = np.empty((len(rr), len(rr)), dtype=dtype)
        bit = 1 << t
        compact = (code & (bit - 1)) + ((code >> (t + 1)) << t)
        for i in range(0, len(rr), 384):
            j = min(i + 384, len(rr))
            part = compact[rr[i:j, None], rr[None, :]] * (width * width)
            part += pos[i:j, None] * width
            part += pos[None, :]
            idx[i:j] = part
        indices.append(idx)
    return indices

def _solve(Y, rr, aa, indices, designs, weights, S, noise, Z, rel, extra, step, G, C):
    K = 80. * (rr[:, None] == rr[None, :])
    covs = []
    for t, design in enumerate(designs):
        cov = weights[t] * _factor(design, S, noise, Z, rel)
        pattern = (design[7] @ cov.reshape(8, -1)).ravel()
        for i in range(0, len(rr), 512):
            j = min(i + 512, len(rr))
            K[i:j] += pattern[indices[t][i:j]]
        covs.append(cov)
    if step:
        for i in range(0, len(rr), 384):
            j = min(i + 384, len(rr))
            K[i:j] += G[rr[i:j, None], rr] * C[aa[i:j, None], aa]
    K[np.diag_indices(len(K))] += extra + 1e-7
    alpha = np.zeros_like(Y)
    alpha[rr, aa], precision = _positive_solve(K, Y[rr, aa], step == 1)
    return alpha, covs, precision

def fit(X, y):
    axes, code, tab, proj, rank = _design()
    n = len(code)
    d = len(LEVELS[1])
    J = np.ones((d, d)) / d
    P = np.eye(d) - J
    rows = _contexts(X)
    cols = X[:, 1]
    obs = np.zeros((n, d))
    obs[rows, cols] = 1.
    Y = np.zeros((n, d))
    Y[rows, cols] = np.arcsin((np.clip(y, 0., 100.) - 53.5) / 58.5)
    count = obs.sum(axis=1)
    mu = Y.sum(axis=1) / np.maximum(count, 1.)
    mu[count == 0] = Y.sum() / max(1., count.sum())
    Y -= mu[:, None] * obs
    var = (Y * Y).sum(axis=1) / np.maximum(count - 1., 1.)
    overall = max(var.mean(), 1e-8)
    distance = (mu[:, None] - mu[None, :]) / 0.17
    W = np.exp(-0.5 * distance ** 2) * (count > 1)[None, :]
    nearby = (W @ var + 1.5 * overall) / (W.sum(axis=1) + 1.5)
    scale = np.sqrt(0.32 * var + 0.63 * nearby + 0.05 * overall)
    Y /= scale[:, None]
    rr, aa = np.nonzero(obs)
    r, a = np.nonzero(obs == 0.)
    S, noise, Z, covariance, correction, shape0 = _moments(
        Y, obs, P, J, code, tab, proj, rank, r, a)
    uncertainty = np.zeros(n)
    if len(r):
        uncertainty = (np.bincount(r, weights=np.diag(covariance), minlength=n)
                       / np.maximum(d - count, 1.))
    designs = [_factor_design(t, axes, code, tab, proj, rank, P,
                              covariance, r, a) for t in range(4)]
    del covariance
    weights = (0.265, 0.365, 0.22, 0.15)
    indices = _indices(rr, aa, code, designs, d)
    rel, extra = 1., 0.
    G, C = np.zeros((n, n)), np.zeros((d, d))
    total = max(np.sum(uncertainty * (d - count)), 1e-8)
    for step in range(4):
        alpha, covs, precision = _solve(Y, rr, aa, indices, designs, weights,
                                        S, noise, Z, rel, extra, step, G, C)
        if step == 3 or not len(r):
            break
        if step == 1:
            extra = _variability(alpha[rr, aa], precision, rr, aa, axes, noise)
        fitted = G @ alpha @ C + 80. * alpha.sum(axis=1)[:, None]
        for t, design in enumerate(designs):
            env, order = design[8:10]
            compact = alpha[order].reshape(len(order), -1)
            component = ((env @ compact) @ covs[t]).sum(axis=0)
            fitted[order] += component.reshape(order.shape + (d,))
        completed = Y.copy()
        completed[r, a] = fitted[r, a]
        updated = completed @ P
        if step == 0:
            m = mu + 80. * scale * alpha.sum(axis=1)
            G, C = _activity(m, axes[1], updated, P, shape0)
        delta = updated - Z
        rel = max(0.80, rel - np.sum(delta * delta) / total)
        Z = Z + (1.95, 1.70, 1.50)[step] * delta
        S = _update(Z, rel * correction, proj, rank, P, noise, shape0)

    intercept = mu + 80. * scale * alpha.sum(axis=1)
    attenuation = np.exp(-0.5 * scale ** 2 * np.clip(rel * uncertainty, 0., 4.))
    coefficients, maps = [], []
    for t, design in enumerate(designs):
        env, order, key, axis = design[8:]
        signal = covs[t] - 0.38 * noise * weights[t] * design[5]
        compact = alpha[order].reshape(len(order), -1)
        scores = (env @ compact).transpose(1, 0, 2).copy()
        coefficients.append((scores, signal.transpose(1, 0, 2).copy()))
        maps.append((key, axis * d))
    return (intercept, scale, attenuation, coefficients, G @ alpha, C), maps, 0

def predict(state, X):
    intercept, scale, attenuation, coefficients, U, C = state[0]
    rows = _contexts(X)
    cols = X[:, 1]
    z = np.sum(U[rows] * C[cols], axis=1)
    for t, pair in enumerate(coefficients):
        scores, loadings = pair
        key, base = state[1][t]
        i = key[rows]
        j = base[rows] + cols
        for k in range(8):
            z += np.sum(scores[i, k, :] * loadings[j, k, :], axis=1)
    z = np.clip(intercept[rows] + scale[rows] * z, -np.pi / 2., np.pi / 2.)
    return np.clip(53.5 + 58.5 * attenuation[rows] * np.sin(z), 0., 100.)
