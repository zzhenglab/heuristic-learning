import numpy as np

A = 31.322366962356064
B = 41.49923118059397
K = B / (4.0*A)
EPS = 1.e-12

def shift(x, k):

    return np.roll(x, -k, axis=-1)

def step(v, k):

    return np.roll(v, -k, axis=-2)

def dot(a, b):
    return np.sum(a*b, axis=-1)

def unit(a):
    length = np.sqrt(dot(a, a))
    if np.any(length <= EPS):
        raise ValueError("Degenerate geometry")
    return a / length[..., None]

def sign(x):

    x = np.asarray(x)
    return np.where(np.isfinite(x) & (np.abs(x) > EPS), np.sign(x), 0).astype(np.int8)

def project(v, n):

    return dot(v, n)

def _plane(X, ref):

    Y = X-X.mean(axis=-2, keepdims=True)
    values, vectors = np.linalg.eigh(Y.swapaxes(-2, -1) @ Y)
    v = vectors[..., :, 0]
    d = dot(v, ref)
    bad = (values[..., 1]-values[..., 0] <= EPS) | (np.abs(d) <= EPS)
    return np.where(bad[..., None], np.nan, v*np.sign(d)[..., None])

def _asin(x):
    return np.arcsin(np.clip(x, -1., 1.))

def geometry(C, H, orientation=1):

    C, H = np.asarray(C, dtype=float), np.asarray(H, dtype=float)
    if C.shape[-2:] != (6, 3) or H.shape != C.shape or not np.isfinite(C).all():
        raise ValueError("Expected paired (...,6,3) arrays with finite carbon ring")
    if orientation not in (-1, 1):
        raise ValueError("Expected a global orientation of +1 or -1")
    valid = np.isfinite(H).all(axis=-1)
    if not (valid | np.isnan(H).all(axis=-1)).all():
        raise ValueError("Absent H requires a full NaN row")
    q = unit(step(C, 1)-C)
    p = -step(q, -1)
    n = orientation*unit(np.cross(q, p))
    u = unit(H-C)
    f = _asin(dot(n, u))

    t = orientation*dot(np.cross(n, step(n, 1)), q)
    dt = t-shift(t, -1)
    delta = dt/3.
    b = -unit(p+q)
    rotated = n*np.cos(delta)[..., None]+b*np.sin(delta)[..., None]
    smooth = unit(step(n, -1)+n+step(n, 1))
    ring = _plane(C[..., None, :, :], n)
    local = _plane(np.stack([step(C, k) for k in range(-2, 3)], axis=-2), n)
    score = dict(tilt=-f, third=-(f+delta), exact=-(f+K*dt),
                 rotated=-_asin(dot(u, rotated)), smooth=-_asin(dot(u, smooth)),
                 ls5=-_asin(dot(u, local)), ls6=-_asin(dot(u, ring)))
    pred = {k: sign(x) for k, x in score.items()}
    disagreement = valid & (pred["tilt"]*pred["third"] == -1)
    return dict(valid=valid, n=n, u=u, p=p, q=q, f=f, t=t, dt=dt,
                score=score, pred=pred, disagree=disagreement)
