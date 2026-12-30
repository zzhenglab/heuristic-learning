import numpy as np
from itertools import combinations, product
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import shortest_path

VARIANT = 4
LIMIT = 16384
COV = {1: .31, 5: .84, 6: .76, 7: .71, 8: .66, 9: .57,
       14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20}
VDW = {1: 1.15, 6: 1.68, 7: 1.55, 8: 1.49, 9: 1.47, 16: 1.8}

def topology(z, R):
    z = np.asarray(z, dtype=np.uint8)
    i, j = np.triu_indices(len(z), 1)
    d = np.median(np.linalg.norm(R[:, i] - R[:, j], axis=-1), axis=0)
    return dict(z=z, d=np.clip(np.rint(d * 1000), 1, 65535).astype('<u2'))

def geometry(z, packed):
    n = len(z)
    D = np.zeros((n, n))
    D[np.triu_indices(n, 1)] = packed * .001
    D += D.T
    rad = np.array([COV.get(int(a), .85) for a in z])
    A = (D < 1.25 * (rad[:, None] + rad)) & (D > 0)
    nbr = [tuple(map(int, np.flatnonzero(a))) for a in A]
    G = np.minimum(100, shortest_path(A, directed=False)).astype(int).tolist()
    def colors(keys):
        ids = {k: i for i, k in enumerate(sorted(set(keys)))}
        return [ids[k] for k in keys]
    c = colors([(int(a), len(b)) for a, b in zip(z, nbr)])
    t = c
    for _ in range(n):
        new = colors([(t[i], tuple(sorted(t[j] for j in b))) for i,b in enumerate(nbr)])
        if new == t:
            break
        t = new
    return D, nbr, G, c, t

def dot(a, b):
    return np.einsum('ij,ij->i', a, b)

def unit(a):
    return a / np.sqrt(dot(a, a)[:, None] + 1e-22)

def pathkey(p, colors):
    q = tuple(colors[i] for i in p)
    return min(q, q[::-1])

def linkage(p, q, t, G):

    a = pathkey(p, t)
    b = pathkey(q, t)
    if (len(a), a) > (len(b), b):
        return linkage(q, p, t, G)
    edges = []
    for u, v in product((p, p[::-1]), (q, q[::-1])):
        if tuple(t[i] for i in u) == a and tuple(t[j] for j in v) == b:
            edges.append(tuple(G[i][j] for i in u for j in v))
            if a == b:
                edges.append(tuple(G[i][j] for j in v for i in u))
    return (a, b, min(edges))

def ref_cos(i, j, k, D):
    a, b, c = D[i,j], D[j,k], D[i,k]
    return np.clip((a*a + b*b - c*c) / (2*a*b), -.99999, .99999)

def design(meta, R):
    z = meta['z']
    D, N, G, c, t = geometry(z, meta['d'])
    atoms = range(len(z))
    pairs = list(combinations(atoms, 2))
    bonds = [(i,j) for i,j in pairs if G[i][j] == 1]
    bends = [(i,j,k) for j in atoms for i,k in combinations(N[j], 2)]
    anh = VARIANT in (2, 4)
    far = VARIANT in (3, 4)
    pool = VARIANT in (2, 3, 4)
    terms = {}

    def add(level, kind, key, x, sd):
        code = (level, kind, key)
        if code in terms:
            terms[code] += sd * x
        else:
            terms[code] = sd * x

    def local(level, kind, p, x, sd, extra=0):
        add(level, kind, (1, pathkey(p,t), extra), x, sd * (.65 if pool else 1.))
        if pool:
            add(level, kind, (0, pathkey(p,c), extra), x, sd * .80)

    def displacement(i, j):
        return R[:,i] - R[:,j]

    def distance(i, j):
        u = displacement(i,j)
        return np.sqrt(dot(u,u) + 1e-20)

    refs = {}
    for p in bonds + bends:
        r = D[p] if len(p) == 2 else np.arccos(ref_cos(*p, D))
        refs.setdefault(pathkey(p,t), []).append(r)
    ref = {k: np.mean(sorted(v)) for k,v in refs.items()}
    vib = []
    for p in bonds + bends:
        b = len(p) == 2
        r = ref[pathkey(p,t)]
        if b:
            strength = 2.23 if min(z[i] for i in p) == 1 else 1.99
            if VARIANT == 2:
                strength *= .86
            x = -np.expm1(-strength * (distance(*p) - r)) / (.04 * strength)
        else:
            i,j,k = p
            cs = dot(unit(displacement(i,j)), unit(displacement(k,j)))
            h = np.arccos(np.clip(cs,-1+1e-12,1-1e-12)) - r
            x = h * (1 - (.0 if VARIANT == 2 else .21)*h) / .08
        vib.append((p, x))
        family = 'stretch' if b else 'bend'
        for power, scale in enumerate(([.55,.65,.026,.004] if b else [.48,.36,.023,.004]),1):
            local(0 if power <= 2 else power-2, family+str(power), p, x**power, scale)

    for j in atoms:
        if len(N[j]) == 3:
            a,b,d = [unit(displacement(i,j)) for i in N[j]]
            h = dot(a, np.cross(b,d)) / .22
            local(0, 'umbrella', (j,), h*h, .45)
            local(2, 'inversion', (j,), h**4, .008)

    for (p,x),(q,y) in combinations(vib,2):
        shared = len(set(p) & set(q))
        gap = 0 if shared else min(G[i][j] for i in p for j in q)
        if gap > (3 if far else 1):
            continue
        same = len(p) == len(q) == 3 and p[1] == q[1]
        if shared:
            amp = .12 if shared > 1 or same or len(q) == 2 else .043
            level = 1
        elif gap == 1:
            amp, level = .022, 3
        elif gap == 2:
            amp, level = .009, 6
        else:
            amp, level = .004, 8
        tag = str(len(p)) + str(len(q))
        k = linkage(p,q,t,G)
        xy = x*y
        if pool:
            g = linkage(p,q,c,G)
            add(level, 'coupled'+tag, (0,g), xy, amp*.82)
            amp *= .58
        add(level, 'coupled'+tag, (1,k), xy, amp)
        if anh and shared:
            for u,v,w in [(p,q,x),(q,p,y)]:
                jk = (linkage(u,v,c,G),pathkey(u,c))
                add(3, 'cubic'+tag, (0,jk), xy*w, .009 if shared > 1 else .005)
                if VARIANT == 2:
                    add(5, 'cubic'+tag,(1,k,pathkey(u,t)),xy*w,.0035)
            if shared > 1 or same:
                add(5, 'mixed4', linkage(p,q,c,G), xy*xy, .0018)

    planes = []
    for j,k in bonds:
        for i,l in product(N[j],N[k]):
            p = (i,j,k,l)
            if len(set(p)) != 4:
                continue
            axis = unit(displacement(k,j))
            u = unit(np.cross(axis, displacement(i,j)))
            v = unit(np.cross(axis, displacement(l,k)))
            cs = dot(u,v)
            a,b = ref_cos(i,j,k,D), ref_cos(j,k,l,D)
            f = (D[i,j]*a - D[j,k] + D[k,l]*b)**2
            h = D[i,j]*np.sqrt(1-a*a)
            w = D[k,l]*np.sqrt(1-b*b)
            dc = (f+h*h+w*w-D[i,l]**2)/(2*h*w)
            sign = 1 if dc >= 0 else -1
            planar = len(N[j]) == len(N[k]) == 3 and abs(dc) > .88
            if planar:
                tilt = (1-sign*cs) * (2/.19**2)
                local(0,'planar',p,tilt,.21,sign)
                local(2,'planar4',p,tilt*tilt,.004,sign)
                if far:
                    planes.append((p, sign, dot(axis,np.cross(u,v))/.19))
                if anh:
                    for q,x in vib:
                        if set(q).issubset(p):
                            key = (linkage(p,q,c,G), sign)
                            add(4,'tilt-stretch',key,tilt*x,.013)
            else:
                prev = np.ones_like(cs)
                now = cs
                for order, sd in enumerate([1.4,.75,.64,.14,.055,.045],1):
                    if order <= 4 or anh:
                        local(0 if order <= 3 else 2,'rot'+str(order),p,now,sd)
                    if order <= 3:
                        for q,x in vib:
                            if not set(q).issubset(p):
                                continue
                            amp = [.103,.063,.047][order-1]
                            key = linkage(p,q,t,G)
                            add(2,'rot-vib'+str(order),key,now*x,amp)
                            if anh and order <= 2:
                                add(4,'rot-stiff'+str(order),linkage(p,q,c,G),now*x*x,.018)
                    prev, now = now, 2*cs*now-prev

    for (p,a,x),(q,b,y) in combinations(planes,2):
        if len(set(p[1:3]) & set(q[1:3])) != 1:
            continue
        if len(set(p) & set(q)) < 3:
            continue
        signs = tuple(sorted((a,b)))
        add(3,'twist-pair',(0,linkage(p,q,c,G),signs),x*y,.048)
        add(5,'twist-pair',(1,linkage(p,q,t,G),signs),x*y,.022)

    for p in pairs:
        i,j = p
        if G[i][j] < 3:
            continue
        r = distance(i,j)
        contact = sum(VDW.get(int(z[k]),1.7) for k in p)
        l = min(5, G[i][j])
        s = .55 if l == 3 else 1.
        u = contact / np.sqrt(r*r + .22**2)
        local(1,'repulsion',p,np.exp(3.45*(contact-r)),.39*s,l)
        local(2,'dispersion',p,u**6,.36*s,l)
        local(2,'charge',p,u,4*s,l)
        if far:
            add(4,'short-wall',(pathkey(p,c),l),np.exp(5.*(contact-r)),.08*s)
    cap = (LIMIT - meta['d'].nbytes - z.nbytes - 8)//4
    if cap < 1 or not terms:
        raise ValueError('Invalid molecular graph or topology budget')
    order = sorted(terms)[:cap]
    return np.column_stack([terms[k] for k in order]), [k[1] for k in order]

def solve(X, y, kinds):

    avg = X.mean(axis=0)
    X = X - avg
    base = y.mean()
    y = y - base
    n, m = X.shape
    gain = np.ones(m)
    noise = [.23, .21, .19, .23][VARIANT-1]
    steps = 4 if VARIANT == 4 else 1
    for iteration in range(steps):
        A = X*gain
        gram = A@A.T if m > n else A.T@A
        gram.flat[::len(gram)+1] += noise**2
        factor = cho_factor(gram, check_finite=False)
        if m > n:
            b = A.T @ cho_solve(factor, y, check_finite=False)
        else:
            b = cho_solve(factor, A.T@y, check_finite=False)
        if iteration == steps-1:
            break
        if m > n:
            eff = (A * cho_solve(factor, A, check_finite=False)).sum(axis=0)
        else:
            eff = 1-noise**2*np.diag(cho_solve(factor, np.eye(m), check_finite=False))
        err = y-A@b
        noise = np.clip(np.sqrt((err@err+12*.20**2)/(max(n-eff.sum(),0)+12)),.055,.58)
        for k in sorted(set(kinds)):
            sel = np.array([name == k for name in kinds])
            ratio = (b[sel]@b[sel]+4)/(eff[sel].sum()+4)
            gain[sel] = np.clip(gain[sel]*ratio**.38,.33,3.)
    beta = (gain*b).astype('<f4')
    return beta, np.array(base-avg@beta, dtype='<f8')

def train(z, R, E):
    R = np.asarray(R,dtype=float)
    meta = topology(z,R)
    X, kinds = design(meta,R)
    beta, bias = solve(X, np.asarray(E,dtype=float).reshape(-1), kinds)
    result = dict(**meta, w=beta, b=bias)
    assert sum(a.nbytes for a in result.values()) <= LIMIT
    return result

def predict(model, R):
    out = np.empty(len(R),float)
    for i in range(0,len(R),1024):
        block = np.asarray(R[i:i+1024],dtype=float)
        out[i:i+len(block)] = design(model,block)[0] @ model['w'] + model['b']
    return out
