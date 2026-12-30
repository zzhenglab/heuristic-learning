import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from itertools import combinations
import numpy as np
from extra import extend, NOISE

class V:
    tape = None

    def __init__(self, value, edges=()):
        self.x = value
        if V.tape is not None:
            self.g = None
            if edges:
                V.tape.append((self, edges))

    def push(self, g):
        if self.x.shape[1] == 1 and g.shape[1] != 1:
            g = g.sum(1, keepdims=True)
        self.g = g if self.g is None else self.g + g

    def __add__(self, b):
        if isinstance(b, V):
            return V(self.x + b.x, ((self, None), (b, None)))
        return V(self.x + b, ((self, None),))

    __radd__ = __add__

    def __neg__(self):
        return self * -1.

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if isinstance(b, V):
            return V(self.x * b.x, ((self, b.x), (b, self.x)))
        return V(self.x * b, ((self, b),))

    __rmul__ = __mul__

    def __pow__(self, p):
        return V(self.x ** p, ((self, p * self.x ** (p-1)),))

    def __truediv__(self, b):
        return self * (b ** -1)

def dot(a, b):
    return V((a.x * b.x).sum(1, keepdims=True), ((a, b.x), (b, a.x)))

def cross(a, b):
    return V(np.cross(a.x, b.x), ((a, lambda g: np.cross(b.x, g)),
                                  (b, lambda g: np.cross(g, a.x))))

def unit(a):
    return a * ((dot(a, a) + 1.e-14) ** -0.5)

def expo(a):
    x = np.exp(a.x)
    return V(x, ((a, x),))

def angle(a):
    q = a.x.clip(-1+1.e-10, 1-1.e-10)
    return V(np.arccos(q), ((a, -(a.x == q).astype(float)/np.sqrt(1-q*q)),))

def ordered(path):
    return min(path, path[::-1])

def reference(R):
    i, j = np.triu_indices(R.shape[1], 1)
    return np.linalg.norm(R[:, i] - R[:, j], axis=-1).mean(0).astype("<f4")

class Graph:
    def __init__(self, z, ref):
        self.z = list(map(int, z))
        self.atoms = range(len(z))
        self.pairs = list(combinations(self.atoms, 2))
        d = np.zeros((len(z), len(z)))
        d[np.triu_indices(len(z), 1)] = ref
        d = d + d.T
        radius = {1:.31, 5:.84, 6:.76, 7:.71, 8:.66, 9:.57, 14:1.11,
                  15:1.07, 16:1.05, 17:1.02, 35:1.20, 53:1.39}
        r = np.array([radius.get(q, .80) for q in self.z])
        link = (d < 1.24*(r[:, None]+r)) & (d > 0)
        self.near = nb = [tuple(map(int, np.flatnonzero(row))) for row in link]
        self.edges = [(i,j) for i,j in self.pairs if link[i,j]]
        steps = np.where(link, 1, 999)
        np.fill_diagonal(steps, 0)
        for k in self.atoms:
            steps = np.minimum(steps, steps[:, k:k+1] + steps[k:k+1, :])
        self.steps = steps

        c = self.z[:]
        for _ in self.atoms:
            desc = [(c[i], tuple(sorted(c[j] for j in nb[i]))) for i in self.atoms]
            palette = {p:k for k,p in enumerate(sorted(set(desc)))}
            nxt = [palette[p] for p in desc]
            if nxt == c:
                break
            c = nxt
        self.c = c
        self.bends = [(i,j,k) for j in self.atoms for i,k in combinations(nb[j],2)]
        self.paths = [(i,j,k,l) for j,k in self.edges for i in nb[j] if i != k
                      for l in nb[k] if l != j and l != i]

        groups = {}
        for p in self.edges + self.bends:
            groups.setdefault(self.key(p), []).append(d[p[0],p[-1]])
        self.dist = {k:float(np.mean(sorted(v))) for k,v in groups.items()}

    def colors(self, p):
        return tuple(self.c[i] for i in p)

    def key(self, p):
        return ordered(self.colors(p))

    def center(self, p):
        return self.dist[self.key(p)]

    def theta(self, p):
        a, b, r = self.center(p[:2]), self.center(p[1:]), self.center(p)
        return np.arccos(np.clip((a*a+b*b-r*r)/(2*a*b), -.99999, .99999))

class Field:
    def __init__(self, graph, R):
        self.graph = g = graph
        self.xyz = [V(x) for x in R.transpose(1,0,2)]
        self.columns = {}
        self.seeds = []
        self.base = np.zeros((len(R),1))
        self.r, self.u, self.b, self.a = {}, {}, {}, {}
        self.vol, self.rot = {}, {}
        for i,j in g.pairs:
            v = self.xyz[j] - self.xyz[i]
            length = (dot(v, v) + 1.e-14) ** .5
            self.r[i,j] = self.r[j,i] = length
            if g.steps[i,j] == 1:
                u = v / length
                self.u[i,j], self.u[j,i] = u, -u
        self.valence()
        self.torsion()
        self.contacts()
        extend(self)

    def add(self, family, key, v, scale):
        k = (family, key)
        if k not in self.columns:
            self.columns[k] = scale*v.x
        else:
            self.columns[k] += scale*v.x
        if V.tape is not None:
            self.seeds.append((k,v,scale))

    def prior(self, v, scale):
        self.base += scale*v.x
        if V.tape is not None:
            self.seeds.append((None,v,scale))

    def valence(self):
        g = self.graph
        for i,j in g.edges:
            p = i,j
            key = g.key(p)
            r0 = g.center(p)
            h = 1 in (g.z[i], g.z[j])
            alpha = 1.87 if h else 2.12
            s = (1-expo((-alpha)*(self.r[p]-r0)))/(alpha*.04)
            self.b[p] = self.b[p[::-1]] = s
            stiff = (710*np.exp(-2.5*(r0-1.10)) if h else
                     np.clip(490*np.exp(-3.16*(r0-1.52)), 170, 1800))
            self.prior(s*s, .0008*stiff)
            for m,scale in enumerate((.75,.25,.014,.0025), 1):
                self.add(10+m, key, s**m, scale)

        for p in g.bends:
            i,j,k = p
            key = g.key(p)
            q = (angle(dot(self.u[j,i], self.u[j,k])) - g.theta(p))*10
            self.a[p] = self.a[p[::-1]] = q
            nh = int(g.z[i]==1) + int(g.z[k]==1)
            self.prior(q*q, (.58,.42,.32)[nh])
            for m,scale in enumerate((.65,.29,.022,.003), 1):
                self.add(20+m,key,q**m,scale)
            self.add(25,key,self.b[i,j]*self.b[j,k],.105)
            for path in (p,p[::-1]):
                s = self.b[path[:2]]
                self.add(26,g.colors(path),s*q,.15)
                self.add(27,g.colors(path),s*q*q,.015)
                self.add(28,g.colors(path),s*s*q,.011)
            t = (self.r[i,k]-g.center(p))*10
            self.add(29,key,t*t,.10)
            self.add(30,key,t**3,.015)

        for j in g.atoms:
            nb = g.near[j]
            if len(nb) != 3:
                continue
            key = (g.c[j],) + tuple(sorted(g.colors(nb)))
            x,y,z = [self.u[j,i] for i in nb]
            p2 = (dot(x,cross(y,z))/.18)**2
            self.vol[j] = p2
            self.add(31,key,p2,.44)
            self.add(32,key,p2*p2,.010)

    def torsion(self):
        g = self.graph
        for p in g.paths:
            i,j,k,l = p
            key = g.key(p)
            axis = self.u[j,k]
            a = unit(cross(axis,self.u[j,i]))
            b = unit(cross(axis,self.u[k,l]))
            c = dot(a,b)
            s = dot(cross(a,b),axis)
            trig = [1., c]
            for _ in range(2,7):
                trig.append(2*c*trig[-1]-trig[-2])
            flat = len(g.near[j]) == len(g.near[k]) == 3
            self.rot[p] = (c,s,flat)
            for m,sc in ((1,.78),(2,1.22 if flat else .55),(3,.36),(4,.075),(6,.026)):
                self.add(40+m,key,trig[m],sc)
            if flat:
                self.add(47,key,(5*s)**4,.003)
            self.add(48,key,self.b[i,j]*self.b[k,l],.052)
            self.add(49,key,self.a[i,j,k]*self.a[j,k,l],.071)
            for path in (p,p[::-1]):
                col = g.colors(path)
                u,v = self.b[path[:2]], self.a[path[:3]]
                self.add(50,col,u*self.a[path[1:]],.052)
                for m,sc in ((1,.083),(2,.047),(3,.021)):
                    self.add(50+m,col,u*trig[m],sc)
                    self.add(53+m,col,v*trig[m],1.40*sc)
            self.add(57,key,self.b[j,k]*c,.12)
            self.add(58,key,self.b[j,k]*trig[2],.084)

    def contacts(self):
        g = self.graph
        for i,j in g.pairs:
            if g.steps[i,j] < 3:
                continue
            p = i,j
            key = g.key(p) + (min(6,int(g.steps[p])),)
            r = self.r[p]
            contact = sum(1.14 if g.z[k]==1 else 1.59 for k in p)

            u = (r*r+.16)**-.5
            self.add(61,key,u,4.)
            self.add(62,key,(contact*u)**6,.29)
            self.add(63,key,expo((-3.6)*(r-contact)),.26)

    def matrices(self, limit):

        self.keys = sorted(self.columns)[:limit]
        return self.base[:,0], np.column_stack([self.columns[k] for k in self.keys])

    def forces(self, w):
        coeff = dict(zip(self.keys,w))
        coeff[None] = 1.
        for k,v,scale in self.seeds:
            if k in coeff:
                v.push(np.full_like(v.x, coeff[k]*scale))
        for v,edges in reversed(V.tape):
            if v.g is None:
                continue
            for parent,jac in edges:
                parent.push(v.g if jac is None else
                            jac(v.g) if callable(jac) else jac*v.g)
        return -np.stack([u.g if u.g is not None else np.zeros_like(u.x)
                          for u in self.xyz], axis=1)

def fit(z, R, E):
    ref = reference(R)
    graph = Graph(z,ref)
    cap = (16384 - ref.nbytes - 8) // 4
    if cap <= 0:
        raise ValueError("Graph too large")
    base, X = Field(graph,R).matrices(cap)
    y = E.reshape(-1) - base
    mu = X.mean(0)
    X -= mu
    rhs = y - y.mean()
    gram = X.T@X if X.shape[1] <= len(y) else X@X.T
    gram.flat[::len(gram)+1] += NOISE**2
    if X.shape[1] <= len(y):
        beta = np.linalg.solve(gram, X.T@rhs)
    else:
        beta = X.T@np.linalg.solve(gram, rhs)
    w = beta.astype("<f4")
    intercept = np.float64(y.mean() - mu@w)
    return dict(ref=ref, w=w, offset=intercept)

def predict(z, R, model, derivatives=True):
    graph = Graph(z,model['ref'])
    w = np.asarray(model['w'], dtype=float)
    offset = float(model['offset'])
    E, F = [], []
    for start in range(0, len(R), 128):
        V.tape = [] if derivatives else None
        try:
            field = Field(graph,R[start:start+128])
            base, X = field.matrices(len(w))
            E.append(base + X@w + offset)
            if derivatives:
                F.append(field.forces(w))
            del field
        finally:
            V.tape = None
    result = dict(E=np.concatenate(E))
    if derivatives:
        result['F'] = np.concatenate(F)
    return result
