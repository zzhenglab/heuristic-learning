import numpy as np

def site(X, Z, i):
    a = X[:,i,None]
    b = Z[None,:,i]
    size = np.array([.65, 1., .69, .7, 1.25])
    polar = np.array([0., 1., .88, -.25, -.20])
    aliphatic = np.array([.85, 0., 0., 1., 0.])
    return size[a]*(a==b) + .28*polar[a]*polar[b] + .17*aliphatic[a]*aliphatic[b]

def kernel(X, Z):
    p, q = site(X, Z, 0), site(X, Z, 1)
    u, v = site(X, Z, 2), site(X, Z, 3)
    a, b, aa, bb = p+q, u+v, p*q, u*v
    el = (X[:,4,None] == Z[None,:,4]).astype(float)
    en = (X[:,5,None] == Z[None,:,5]).astype(float)
    l = .08*el + .92*((X[:,4,None]==0) == (Z[None,:,4]==0))
    n = .06*en + .94*(np.minimum(X[:,5,None],2) == np.minimum(Z[None,:,5],2))
    f = (X[:,5,None]==1) & (Z[None,:,5]==1)
    k = 200 + 90*l + 140*n + 22*a + 9*b + 4*el + 4*en
    k += 16*l*n + 4*aa + 2*bb + 2*a*b
    k += (2*l + 5*n)*a + (l + 2*n)*b
    k += (.15*l + .25*n + 1.5*f)*(aa+bb+a*b) + .3*l*n*(a+b)
    k += (.22+.55*f)*(aa*b+a*bb) + (.8+5*f)*aa*bb
    return k

def solve(k, d, y):
    t = np.linalg.cholesky(k + np.diag(d))
    v = y.copy()
    for i in range(len(y)):
        v[i] = (v[i] - t[i,:i] @ v[:i])/t[i,i]
    for i in range(len(y)-1,-1,-1):
        v[i] = (v[i] - t[i+1:,i] @ v[i+1:])/t[i,i]
    return v

def fit(X, y):
    k = kernel(X, X)
    d = np.full(len(y), 5.)
    for i in range(4):
        w = solve(k, d, y)
        d = 1.7*np.sqrt(1. + ((d*w)/.85)**2)
    return (X.copy(), w), len(y), len(y)

def predict(state, X):
    z, w = state
    return kernel(X, z) @ w
