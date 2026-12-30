import numpy as np

def periodic(c):
    z = np.arange(104)
    row = np.searchsorted([0,2,10,18,36,54,86,118],z)
    col = z - np.array([0,0,2,10,18,36,54,86])[row]
    col = np.where((row<=3)&(col>2),col+10,col)
    col[2] = 18
    col = np.where(row>=6,np.maximum(3,col-14),col)
    col[[55,56,87,88]] = [1,2,1,2]
    en = np.array([0,2.2,3,
        .98,1.57,2.04,2.55,3.04,3.44,3.98,4,
        .93,1.31,1.61,1.9,2.19,2.58,3.16,3,
        .82,1,1.36,1.54,1.63,1.66,1.55,1.83,1.88,1.91,1.9,1.65,1.81,2.01,2.18,2.55,2.96,3,
        .82,.95,1.22,1.33,1.6,2.16,1.9,2.2,2.28,2.2,1.93,1.69,1.78,1.96,2.05,2.1,2.66,2.6,
        .79,.89]+[1.15]*15+[1.3,1.5,2.36,1.9,2.2,2.2,2.28,2.54,2,1.62,2.33,2.02,2,2.2,2.2,
        .7,.9]+[1.3]*15)
    val = np.where(col>=13,col-10,col)
    p = np.column_stack([row*.17,col*.05,en*.53,val*.07,(col>12)*.6,
                         ((col>2)&(col<=12))*.6,(col<3)*.6])
    u = c@p
    w = np.sqrt(np.maximum(c@(p*p)-u*u,0))
    return np.column_stack([u,w,.55*(c@np.eye(19)[col])])

def features(x,ref=None):
    c = x['c']
    v = np.log(x['v']/17.0)
    d = x['d']
    q = np.log(d) - np.log(x['v'])[:,None]/3
    a = np.column_stack([v,np.log(d[:,0]/2.5)])
    if ref is None:
        ref = np.linalg.solve(c.T@c+.2*np.eye(104),c.T@a)
    g = np.column_stack([v*.65,np.log(d[:,0]/2.5),q*3.15,
                         2.1*x['s']/d,.76*(d-x['lo'])/d,.76*(x['hi']-d)/d,
                         (a-c@ref)*np.array([1.35,2.8]),periodic(c)])
    return .48*c+.15*np.sqrt(c),g,1.94-.55*v,ref

def dist(x,y):
    a = -2*(x@y.T)
    a += (x*x).sum(1)[:,None]
    a += (y*y).sum(1)
    return np.maximum(a,0,out=a)

def mat(z):
    np.sqrt(z,out=z)
    z *= -2.15
    return (1-z)*np.exp(z,out=z)

def kernel(c,g,a,b):
    k = 2*(c@a.T)+1.6*(g@b.T)+2
    r = dist(g,b)
    t = dist(c,a)
    t += r
    k += mat(t)
    k += .35*mat(r)
    return k

def noise(c,g,z):
    n = len(c)
    i = np.random.default_rng(420).choice(n,min(n,1400),replace=False)
    a,b = c[i],g[i]
    f = np.empty((n,len(i)))
    for j in range(0,n,512):
        f[j:j+512] = kernel(c[j:j+512],g[j:j+512],a,b)
    h = f.T@f+.22*f[i]
    h.flat[::len(i)+1] += 1.e-6
    beta = np.linalg.solve(h,f.T@z)
    err = z-f@beta
    return .023 + np.minimum(30,.1*(err/.115)**4)

def fit(x,y):
    c,g,base,ref = features(x)
    m = g.mean(0)
    g -= m
    n = len(y)
    L = np.empty((n,n))
    z = y-base
    diag = noise(c,g,z)
    step = 384
    for j in range(0,n,step):
        e = min(n,j+step)
        h = e-j
        p = kernel(c[j:], g[j:], c[j:e], g[j:e])
        if j:
            p -= L[j:,:j]@L[j:e,:j].T
        p[:h].flat[::h+1] += diag[j:e]
        T = np.linalg.inv(np.linalg.cholesky(p[:h]))
        L[j:e,j:e] = T
        L[e:,j:e] = p[h:]@T.T
        z[j:e] = T@(z[j:e]-L[j:e,:j]@z[:j])
    for j in reversed(range(0,n,step)):
        e = min(n,j+step)
        z[j:e] = L[j:e,j:e].T@(z[j:e]-L[e:,j:e].T@z[e:])
    return (z,ref),(m,c,g)

def predict(x,state):
    (z,ref),(m,a,b) = state
    c,g,p,_ = features(x,ref)
    g -= m
    for j in range(0,len(p),256):
        p[j:j+256] += kernel(c[j:j+256],g[j:j+256],a,b)@z
    return p
