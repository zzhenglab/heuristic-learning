import numpy as np

def dot(a,b):
    return np.sum(a*b,axis=-1)

def norm(a):
    return np.sqrt(dot(a,a))

def unit(a):
    return a/norm(a)[:,:,None]

def pairs(X):
    i, j = np.triu_indices(12, 1)
    rr = np.where(np.arange(12) < 6, 1.398, 2.486)
    ref = np.sqrt(rr[i]**2 + rr[j]**2 - 2*rr[i]*rr[j]*np.cos((i-j)*np.pi/3))
    delta = X[:, i] - X[:, j]
    d = 70*ref[:,None]*(1/np.sqrt(np.sum(delta**2, axis=2)).T - 1/ref[:, None])
    p = np.arange(12)
    perms = np.array([6*(p//6) + (k + s*p)%6 for k in range(6) for s in (-1, 1)])
    a = np.minimum(perms[:,i], perms[:,j])
    b = np.maximum(perms[:,i], perms[:,j])
    ids = (23-a)*a//2 + b-a-1
    x = ids[:, np.arange(66) == np.min(ids, axis=0)]
    m, n = np.triu_indices(66)
    u = np.minimum(ids[:,m], ids[:,n])
    v = np.maximum(ids[:,m], ids[:,n])
    use = 66*m+n == np.min(66*u+v, axis=0)
    u, v = u[:, use], v[:, use]
    linear = d[x].mean(axis=0)
    quad = sum(d[u[k]]*d[v[k]] for k in range(12))/12
    return np.vstack((linear, quad)).T

def features(X):
    c = X[:,:6]
    ch = X[:,6:]-c
    cc = np.roll(c,-1,axis=1)-c
    h = unit(ch)
    e = unit(cc)
    prev = np.roll(e,1,axis=1)
    n = unit(np.cross(prev,e))
    r = (1-np.exp(-2.05*(norm(cc)-1.397)))/0.05
    t = (1-np.exp(-1.95*(norm(ch)-1.089)))/0.04
    a = (np.arccos(-dot(e,prev))-2*np.pi/3)/0.035
    q = dot(h,unit(prev+e))/0.05
    z = dot(h,n)/0.08
    d = dot(np.cross(n,np.roll(n,-1,axis=1)),e)/0.07
    F = [r.mean(axis=1), t.mean(axis=1), a.mean(axis=1)]
    V = [r,t,a,q,z,d]
    par = [1,1,1,-1,-1,1]
    edge = [1,0,0,0,0,1]
    for i in range(6):
        for j in range(i,6):
            if (i<4) != (j<4):
                continue
            sign = par[i]*par[j]
            for k in range(6):
                rev = (edge[i]-edge[j]-k)%6
                if k>rev or (k==rev and sign<0):
                    continue
                v = np.roll(V[j],-k,axis=1)+sign*np.roll(V[j],-rev,axis=1)
                F.append((V[i]*v).mean(axis=1)/2)
    F = [8*x for x in F]
    rm = np.roll(r,1,axis=1)
    dm = np.roll(d,1,axis=1)
    local = [(r+rm)*0.7,t,a,(r-rm)*0.7,q,z,(d+dm)*0.7,(d-dm)*0.7]
    symmetry = [0,0,0,1,1,3,2,3]
    for i in range(8):
        for j in range(i,8):
            for k in range(j,8):
                if symmetry[i]^symmetry[j]^symmetry[k] == 0:
                    F.append((local[i]*local[j]*local[k]).mean(axis=1))
    across = [r,d]
    labels = [0,2]
    for x,code in ((t,0),(a,0),(q,1),(z,3)):
        xp = np.roll(x,-1,axis=1)
        across.extend([(x+xp)*0.7,(x-xp)*0.7])
        labels.extend([code,code^1])
    for x,code in ((r,0),(d,2)):
        xm = np.roll(x,1,axis=1)
        xp = np.roll(x,-1,axis=1)
        across.extend([(xm+xp)*0.7,(xm-xp)*0.7])
        labels.extend([code,code^1])
    for i in range(len(across)):
        for j in range(i,len(across)):
            for k in range(j,len(across)):
                if labels[i]^labels[j]^labels[k] == 0:
                    F.append(0.5*(across[i]*across[j]*across[k]).mean(axis=1))
    for x in V:
        F.append(0.15*(x**4).mean(axis=1))
    return np.column_stack((np.array(F).T, 10*pairs(X)))

def fit(X, y):
    A = features(X)
    mu = A.mean(axis=0)
    A = A-mu
    w = np.linalg.solve(A.T@A + 0.2*np.eye(A.shape[1]), A.T@(y-y.mean()))
    return (y.mean()-mu@w, w), len(w)+1, 0

def predict(state, X):
    b, w = state
    return b + features(X)@w
