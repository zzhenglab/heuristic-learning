import numpy as np

def profile(data, initial, prior_n, noise, iters):
    cov = initial
    for step in range(iters):
        s = prior_n * initial
        for a, z in data:
            t = cov[:,a]
            u = np.linalg.solve(t[a]+noise*np.eye(len(a)), t.T)
            m = z @ u
            s += np.outer(m,m) + cov - t @ u
        cov = (s+s.T)/(2*(len(data)+prior_n))
    return cov

def same(z):
    return (z[:,None]==z[None,:]).astype(float)

def condition():
    t = np.arange(60)
    u,v = t//15,t%15
    l = .72*same(u)+.16*same(np.array([0,0,1,2])[u])+.12*same(np.array([0,1,1,0])[u])
    h = (.29*same(v)+.37*same(v%5)+.20*same(v//5)
          +.14*same(np.array([0,1,1,2,2])[v%5]))
    return .06+.01*l+.01*h+.01*l*h, .49+.17*l+.17*h+.17*l*h

def share(b):
    return np.array([.85,1.45,.9])[b]

def row(X):
    return X[:,0]*15+X[:,3]

def reduce_matrix(D,z,n):
    F = np.eye(n)[z]
    return F.T @ D @ F

def pooled(z,ratio,weight):
    return (np.bincount(z,weights=ratio)+weight)[z]/(np.bincount(z)+weight)[z]

def refine(X,y,start,noise,b,common):
    g,total = condition()
    g = g*share(b)**2
    prior = total-g
    a,v = X[:,1],row(X)
    cov,R = start,prior
    shared = g[np.ix_(v,v)]*common[np.ix_(a,a)]
    n = np.full(len(y),noise)
    weight = [40.,16.,180.][b]
    strength = [.85,1.15,8.][b]
    for step in range(10):
        r = R[np.ix_(v,v)]
        c = cov[np.ix_(a,a)]
        M = r*c+shared
        M.flat[::len(y)+1] += n
        P = np.linalg.inv(M)
        w = P @ y
        G = np.outer(w,w)-P
        D = reduce_matrix(G*r,a,22)
        U = reduce_matrix(G*c,v,60)
        S = 60.*cov + cov @ D @ cov
        T = 22.*R + R @ U @ R
        cov = (S+S.T+16.*start)/136.
        R = (T+T.T+2.*weight*prior)/(44.+2.*weight)
        ratio = (n+n*n*np.diag(G))/noise
        scale = (np.sum(ratio)+40.)/(len(y)+40.)
        n = noise*pooled(a,ratio,7.*strength)*pooled(v,ratio,4.*strength)/(scale**.65)
        n = np.clip(n,noise*.18,noise*8.)
    return cov,R,n

def kernel(X, Z, Cs, Rs):
    g,total = condition()
    p,q = row(X),row(Z)
    K = g[np.ix_(p,q)] * Cs[0][np.ix_(X[:,1],Z[:,1])]
    K *= share(X[:,2])[:,None]
    K *= share(Z[:,2])[None,:]
    for b in range(3):
        i = np.where(X[:,2]==b)[0]
        j = np.where(Z[:,2]==b)[0]
        r = Rs[b][np.ix_(p[i],q[j])]
        K[np.ix_(i,j)] += r * Cs[1+b][np.ix_(X[i,1], Z[j,1])]
    return K

def fit(X, y):
    y = np.where(X[:,2]==1,12.*(np.sqrt(2.+np.maximum(y,0.))-np.sqrt(2.)),y)
    R = X[:,2]*60+row(X)
    data = []
    for i in range(180):
        j = np.where(R == i)[0]
        j = j[np.argsort(X[j,1])]
        data.append((X[j,1], y[j]))
    C = profile(data, 1800.+170.*np.eye(22), 0.,29.,16)
    noise = np.array([18.,36.,21.])
    n = np.empty(len(y))
    Cs, Rs = [C], []
    for b in range(3):
        u = X[:,2]==b
        S = profile(data[60*b:60*b+60],C,6.,noise[b],14)
        d,r,n[u] = refine(X[u],y[u],S,noise[b],b,C)
        Cs.append(d)
        Rs.append(r)
    K = kernel(X, X, Cs, Rs)
    K.flat[::len(y)+1] += n
    return ((np.linalg.solve(K, y), Cs, Rs),X,len(y))

def predict(state, X):
    (alpha,Cs,Rs), Z, _ = state
    t = kernel(X, Z, Cs, Rs) @ alpha
    return np.where(X[:,2]==1,(np.maximum(0.,t)/12.+np.sqrt(2.))**2 - 2. + .42,t)
