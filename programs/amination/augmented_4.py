import numpy as np

def _helmert(n):
    h = np.zeros((n, n))
    h[:, 0] = 1.0 / np.sqrt(n)
    for j in range(1, n):
        h[:j, j] = 1.0 / np.sqrt(j * (j + 1))
        h[j, j] = -j * h[0, j]
    return h

def _inverse(a):
    n = len(a)
    if n <= 210:
        z = np.linalg.inv(a)
        return 0.5 * (z + z.T)
    k = n // 2
    x = _inverse(a[:k, :k])
    b = a[:k, k:]
    r = x @ b
    s = _inverse(a[k:, k:] - b.T @ r)
    f = r @ s
    z = np.empty((n, n))
    z[:k, :k] = x + f @ r.T
    z[:k, k:] = -f
    z[k:, :k] = -f.T
    z[k:, k:] = s
    return z

def _structure():
    hal = LEVELS[3]
    atoms = [s[:1] if s[0] == "I" else s[:2] for s in hal]
    rings = [s[len(a):] for s, a in zip(hal, atoms)]
    aa = sorted(set(atoms))
    rr = sorted(set(rings))
    ai = np.array([aa.index(a) for a in atoms], dtype=np.int64)
    ri = np.array([rr.index(r) for r in rings], dtype=np.int64)
    ng, ns = len(aa), len(rr)
    g, s = _helmert(ng), _helmert(ns)
    u = np.kron(g, s)
    ix = np.indices((ng, ns)).reshape(2, -1)
    eq = (2 * (ix[0, :, None] == ix[0, None, :]) +
          (ix[1, :, None] == ix[1, None, :])).astype(np.int32)
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    prod = np.ones((4, 4))
    for j, n in enumerate((ng, ns)):
        prod *= np.where(bits[None, :, j] == 0, 1.0 / n,
                         bits[:, None, j] - 1.0 / n)
    proj = prod[eq].transpose(2, 0, 1).copy()
    df = np.array([1, ns - 1, ng - 1, (ng - 1) * (ns - 1)])
    t = ng * ns
    ii, jj = np.nonzero(np.arange(t)[:, None] >= np.arange(t)[None, :])
    code = np.empty((t, t), dtype=np.int32)
    code[ii, jj] = np.arange(len(ii))
    code[jj, ii] = np.arange(len(ii))
    return ai, ri, g, s, u, code, ii, jj, proj, df

def _chemical_prior(h):
    features = []
    for s in LEVELS[1]:
        features.append([
            float("C=NO" in s or s.endswith("ON=C1") or "ON=C1)" in s),
            float("=O" in s),
            float("C(OCC)" in s or "CCOC" in s),
            float("C2=" in s or "C12" in s),
            float("N(" in s or "N2" in s),
            float(s.startswith("CC1")),
            float("C1=NO" in s),
            float("C12" in s),
            len(s) / 25.0
        ])
    f = np.array(features)
    dist = np.sum((f[:, None, :] - f[None, :, :]) ** 2, axis=2)
    k = h[:, 1:].T @ np.exp(-0.59 * dist) @ h[:, 1:]
    return k * ((len(h) - 1) / max(np.trace(k), 1.e-8))

def _initial(data, seen):
    count = seen.sum(axis=1)
    r = data.sum(axis=1) / np.maximum(count, 1)
    for _ in range(6):
        z = np.column_stack((np.ones(len(r)), r))
        gram = np.einsum("ta,ti,tj->aij", seen, z, z)
        gram[:, 0, 0] += 1.0
        gram[:, 1, 1] += 4800.0
        rhs = (data - seen * r[:, None]).T @ z
        beta = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
        beta -= beta.mean(axis=0)
        a = beta[:, 0]
        b = 1.0 + beta[:, 1]
        r = ((data - seen * a) @ b) / np.maximum(seen @ (b * b), 0.25)
    return np.where(seen, data, a + r[:, None] * b)

def _stationary(w, df, order, chem):
    w = 0.5 * (w + w.transpose(0, 2, 1))
    m = w.shape[1] - 1
    eye = np.eye(m)
    d = df.astype(float)
    active = (order > 0).astype(float)
    high = d * (order >= 3)
    v = np.maximum(w[:, 0, 0], 1.e-7)
    c = w[:, 1:, 0]
    pooled = (d * active) @ c / max((d * active) @ v, 1.e-7)
    spread = w[:, 1:, 1:]
    z = c / v[:, None]
    raw = spread - c[:, :, None] * z[:, None, :]
    hh = np.sum(high[:, None, None] * raw, axis=0) / high.sum()
    ev = np.linalg.eigvalsh(hh)
    noise = max(0.65, 1.03 * np.median(ev[3:15]))
    strength = np.maximum(v - noise, 0.0)
    rel = strength / (strength + 3.0 * noise)
    mix = d / (d + 6.0) * rel
    slope = (1.0 - mix[:, None]) * pooled + mix[:, None] * z
    b = slope * (strength / v)[:, None]
    err = z - b
    res = raw + v[:, None, None] * err[:, :, None] * err[:, None, :]
    avg = np.trace(res, axis1=1, axis2=2) / m
    sig = np.maximum(avg - noise, 0.0)
    wt = d * active * sig / np.maximum(avg, noise) ** 1.5
    p = np.sum(wt[:, None, None] * (res - noise * eye), axis=0)
    val, vec = np.linalg.eigh(p)
    val = np.maximum(val, 0.0)
    if val.sum() > 1.e-9:
        p = (vec * (m * val / val.sum())) @ vec.T
    else:
        p = eye
    p = 0.72 * p + 0.16 * eye + 0.12 * chem
    amount = d * sig / (sig + noise)
    alpha = amount / (amount + 24.0)
    base = noise * eye + sig[:, None, None] * p
    reg = base + alpha[:, None, None] * (res - base)
    k = np.zeros_like(w)
    k[:, 1:, 1:] = reg
    k[:, 0, 0] = noise
    direction = np.column_stack((np.ones(len(d)), slope))
    k += strength[:, None, None] * direction[:, :, None] * direction[:, None, :]
    k[0] = 0.0
    k[0, 0, 0] = max(1000.0, w[0, 0, 0] + 1000.0)
    k[0, 1:, 1:] = max(500.0, avg[0]) * (0.60 * eye + 0.40 * p)
    k += np.eye(m + 1) * (0.025 * noise)
    return k, noise

def _kernel(w, dh, uc, u, chem, nl, nb, a, anchor):
    n = nl * nb
    size = n * a
    wg = u.T @ w @ u
    agg = np.sum(dh[1:, None, None] * wg[1:], axis=0)
    cross = np.einsum("ci,cj,iaj->ca", uc, uc,
                      agg[:, ::a].reshape(n, a, n)).reshape(nl, nb, a)
    energy = max(cross[:, :, 0].mean(), 1.e-6)
    amplitude = anchor[:, :, :1]
    weight = 2.0 * energy / (energy + amplitude * amplitude)
    cross += weight * amplitude * anchor
    v = np.maximum(cross[:, :, :1], 1.e-8)
    scale = max(v.mean(), 1.e-6)
    common = cross.sum(axis=(0, 1)) / max(v.sum(), 1.e-8)
    err = cross - v * common
    base = err.sum(axis=0, keepdims=True)
    base /= v.sum(axis=0, keepdims=True) + 1.4 * scale
    lig = (err - v * base).sum(axis=1, keepdims=True)
    lig /= v.sum(axis=1, keepdims=True) + 1.9 * scale
    interaction = (err - v * (base + lig)) / (v + 2.8 * scale)
    delta = (base + lig + interaction).reshape(n, a)
    delta[:, 0] = 0.0
    shear = np.zeros((size, size))
    shear[:, ::a] = np.einsum("ci,cj,ca->iaj", uc, uc, delta).reshape(size, n)
    minus = np.eye(size) - shear
    wg[1:] = minus @ wg[1:] @ minus.T
    modes = (2 * (np.arange(n) // nb > 0) + (np.arange(n) % nb > 0)).astype(int)
    dc = np.array([1, nb - 1, nl - 1, (nl - 1) * (nb - 1)])
    order = np.array([0, 1, 1, 2])
    dd = (dh[:, None] * dc[None, :]).ravel()
    oo = (order[:, None] + order[None, :]).ravel()
    blocks = wg.reshape(4, n, a, n, a).transpose(0, 1, 3, 2, 4)
    ids = np.arange(n)
    diagonal = blocks[:, ids, ids]
    avg = np.stack([diagonal[:, modes == j].mean(axis=1)
                    for j in range(4)], axis=1)
    prior, noise = _stationary(avg.reshape(16, a, a), dd, oo, chem)
    prior = prior.reshape(4, 4, a, a)[:, modes]
    var0 = prior[:, :, 0, 0]
    slope = prior[:, :, 1:, 0] / var0[:, :, None]
    residual = np.trace(prior[:, :, 1:, 1:], axis1=2, axis2=3)
    residual -= var0 * np.sum(slope * slope, axis=2)
    sd = np.sqrt(np.maximum(residual / (a - 1), 0.25 * noise))
    sm = np.sqrt(var0)
    whiten = np.eye(a) / sd[:, :, None, None]
    whiten[:, :, 0, 0] = 1.0 / sm
    whiten[:, :, 1:, 0] = -slope / sd[:, :, None]
    restore = np.eye(a) * sd[:, :, None, None]
    restore[:, :, 0, 0] = sm
    restore[:, :, 1:, 0] = slope * sm[:, :, None]
    norm = (whiten[1:, :, None] @ blocks[1:] @
            whiten[1:, None, :].transpose(0, 1, 2, 4, 3))
    pool = np.sum(dh[1:, None, None, None, None] * norm, axis=0) / dh[1:].sum()
    target = 0.04 * pool
    layout = np.arange(n).reshape(nl, nb)
    for grid, weight in ((layout, 0.63), (layout.T, 0.33)):
        for group in (grid[:1], grid[1:]):
            z = pool[group[:, :, None], group[:, None, :]].mean(axis=0)
            for q in group:
                target[q[:, None], q[None, :]] += weight * z
    shape = pool[ids, ids].mean(axis=0)
    metric = np.linalg.inv(0.60 * shape + 0.40 * np.eye(a))
    part = np.einsum("gijab,ab->gij", norm, metric)
    corr = np.sum(dh[1:, None, None] * part, axis=0)
    corr *= n / max(np.trace(corr), 1.e-8)
    part *= (n / np.maximum(np.trace(part, axis1=1, axis2=2), 1.e-8))[:, None, None]
    frac = (0.56 * dh[1:] / (dh[1:] + 4.0))[:, None, None]
    link = (0.92 - frac) * corr + frac * part
    val, vec = np.linalg.eigh(0.5 * (link + link.transpose(0, 2, 1)))
    mix = (vec * np.sqrt(np.clip(0.08 + val, 0.17, 3.5))[:, None, :]) @ vec.transpose(0, 2, 1)
    standard = whiten[1:] @ prior[1:] @ whiten[1:].transpose(0, 1, 3, 2)
    shared = np.einsum("gik,gjk,gkxy->gijxy", mix, mix, standard)
    joined = 0.60 * shared + 0.40 * target
    cov = np.zeros_like(blocks)
    cov[0, ids, ids] = prior[0]
    cov[1:] = (restore[1:, :, None] @ joined @
               restore[1:, None, :].transpose(0, 1, 2, 4, 3))
    cov = cov.transpose(0, 1, 3, 2, 4).reshape(4, size, size)
    plus = np.eye(size) + shear
    cov[1:] = plus @ cov[1:] @ plus.T
    prec = u @ np.linalg.inv(cov) @ u.T
    return 0.5 * (prec + prec.transpose(0, 2, 1)), noise

def _assay(fill, seen, proj, prec, v, rr, cc):
    size = fill.shape[1]
    score = ((proj @ fill) @ prec).sum(axis=0)
    diag = np.maximum(np.einsum("ghh,gii->hi", proj, prec), 1.e-9)
    iv = 1.0 / np.maximum(np.diag(v), 1.e-9)
    ratio = iv.sum() / max(diag[rr, cc].sum(), 1.e-9)
    count = np.bincount(cc, minlength=size)
    info = np.bincount(cc, weights=iv / diag[rr, cc], minlength=size)
    info = np.maximum(diag * (info + 5.0 * ratio) / (count + 5.0), 1.e-8)
    z = score / np.sqrt(info)
    scale = max(0.68, np.median(np.abs(z[seen])) / 0.67449)
    prob = 1.0 / (1.0 + 82.0 * np.exp(-0.42857 * (z / scale) ** 2))
    return seen * np.clip(0.76 * prob * score / info, -24.0, 24.0)

def _electrophiles(fill, proj, prec, aggregate, code, dh):
    eye = np.eye(len(fill))
    stats = (prec.reshape(4, -1) @ aggregate.T)[:, code] / (2.0 - eye)
    stats += (fill @ prec) @ fill.T
    p = proj[1:]
    d = dh[1:]
    z = p @ stats[1:] @ p
    energy = np.maximum(np.trace(z, axis1=1, axis2=2) / d, 1.e-8)
    within = np.sum(z / energy[:, None, None], axis=0)
    shared = np.sum(stats[1:] * d[:, None, None], axis=0) / d.sum()
    var = np.trace(p @ shared @ p, axis1=1, axis2=2) / d
    sd = np.sqrt(np.maximum(var, 1.e-8))
    shrink = np.sum(p / sd[:, None, None], axis=0)
    expand = np.sum(p * sd[:, None, None], axis=0)
    joint = shrink @ shared @ shrink
    k = 0.08 * eye + 0.92 * proj[0] + 0.26 * within + 0.66 * joint
    val, vec = np.linalg.eigh(0.5 * (k + k.T))
    invroot = (vec / np.sqrt(np.maximum(val, 0.21))) @ vec.T
    transform = proj[0] + expand @ invroot @ shrink
    out = transform.T @ proj @ transform
    return 0.5 * (out + out.transpose(0, 2, 1))

def fit(X, y):
    ai, ri, g, s, uh, code, ii, jj, basis, dh = _structure()
    proj = basis
    prod = proj[:, ii, jj].T
    nl, a, nb = len(LEVELS[0]), len(LEVELS[1]), len(LEVELS[2])
    l, b, h = _helmert(nl), _helmert(nb), _helmert(a)
    uc = np.kron(l, b)
    u = np.kron(uc, h)
    chem = _chemical_prior(h)
    t, size = len(uh), len(u)
    row = ai[X[:, 3]] * len(s) + ri[X[:, 3]]
    col = (X[:, 0] * nb + X[:, 2]) * a + X[:, 1]
    key = row * size + col
    ix = np.lexsort((y, key))
    key = key[ix]
    z = 55.0 * np.arcsin((np.clip(y[ix], 0.0, 100.0) - 55.0) / 59.0)
    offset = np.mean(z)
    lower = 55.0 * np.arcsin(-55.0 / 59.0) - offset
    counts = np.bincount(key, minlength=t * size).reshape(t, size)
    data = np.bincount(key, weights=z - offset, minlength=t * size).reshape(t, size)
    data /= np.maximum(counts, 1)
    seen = counts > 0
    fill = _initial(data.reshape(-1, a), seen.reshape(-1, a)).reshape(t, size)
    rr, cc = np.nonzero(~seen)
    missing = len(rr)
    if missing:
        pattern = code[rr[:, None], rr[None, :]] * (size * size)
        pattern += (cc[:, None] * size + cc[None, :]).astype(np.int32)
    extra = np.zeros((4, size, size))
    variance = 0.0
    for step in range(8):
        w = (fill.T @ (proj @ fill) + extra) / dh[:, None, None]
        anchor = (fill.mean(axis=0).reshape(nl, nb, a) - lower) @ h
        prec, noise = _kernel(w, dh, uc, u, chem, nl, nb, a, anchor)
        if not missing:
            variance = noise
            break
        lookup = (prod @ prec.reshape(4, size * size)).ravel()
        v = _inverse(lookup[pattern])
        del lookup
        rhs = ((proj @ data) @ prec).sum(axis=0)
        fill[rr, cc] = -(v @ rhs[rr, cc])
        variance = np.trace(v) / missing
        if step == 3:
            delta = _assay(fill, seen, proj, prec, v, rr, cc)
            data -= delta
            fill -= delta
            change = ((proj @ delta) @ prec).sum(axis=0)
            fill[rr, cc] += v @ change[rr, cc]
        if step < 7:
            aggregate = np.bincount(pattern.ravel(), weights=v.ravel(),
                                    minlength=len(prod) * size * size).reshape(len(prod), -1)
            if step >= 2:
                proj = _electrophiles(fill, basis, prec, aggregate, code, dh)
                prod = proj[:, ii, jj].T
            extra = (prod.T @ aggregate).reshape(4, size, size)
            del aggregate
        del v
    fitted = fill - 0.56 * noise * ((proj @ fill) @ prec).sum(axis=0)
    coef = uh.T @ fitted @ u
    attenuation = np.exp(-0.5 * variance / (55.0 ** 2))
    learned = (coef, float(offset), float(attenuation))
    auxiliary = (l, b, h, g, s, ai, ri)
    return learned, auxiliary, 0

def predict(state, X):
    (coef, offset, attenuation), (l, b, h, g, s, ai, ri), _ = state
    out = np.empty(len(X))
    for start in range(0, len(X), 1024):
        q = X[start:start + 1024]
        left = np.einsum("ni,nj->nij", g[ai[q[:, 3]]],
                         s[ri[q[:, 3]]]).reshape(len(q), coef.shape[0])
        right = np.einsum("ni,nj,nk->nijk", l[q[:, 0]], b[q[:, 2]],
                          h[q[:, 1]]).reshape(len(q), coef.shape[1])
        z = offset + np.sum((left @ coef) * right, axis=1)
        out[start:start + len(q)] = 55.0 + 59.0 * attenuation * np.sin(
            np.clip(z / 55.0, -np.pi / 2, np.pi / 2))
    return np.clip(out, 0.0, 100.0)
