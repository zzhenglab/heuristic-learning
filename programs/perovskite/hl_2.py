import numpy as np
from scipy.linalg import solve_triangular, cholesky, cho_solve
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import LinearOperator, gmres

Z = (3,4,5,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,55,56,57,72,73,74,75,76,77,78,79,80,81,82,83)

def elements():
    electroneg = np.array([
        0.98,1.57,2.04,0.93,1.31,1.61,1.90,
        0.82,1.00,1.36,1.54,1.63,1.66,1.55,1.83,1.88,1.91,1.90,1.65,1.81,2.01,2.18,
        0.82,0.95,1.22,1.33,1.60,2.16,2.20,2.28,2.20,1.93,1.69,1.78,1.96,2.05,2.10,
        0.79,0.89,1.10,1.30,1.50,2.36,1.90,2.20,2.20,2.28,2.54,2.,1.62,2.33,2.02])
    radius = np.array([
        128,96,84,166,141,121,111,
        203,176,170,160,153,139,139,132,126,124,132,122,122,120,119,
        220,195,190,175,164,154,146,142,139,145,144,142,139,139,138,
        244,215,207,175,170,162,151,144,141,136,136,132,145,146,148])
    val = np.array([
        1,2,3,1,2,3,4,
        1,2,3,4,5,5,4,3,3,2,2,2,3,4,5,
        1,2,3,4,5,6,4,3,2,1,2,3,4,5,6,
        1,2,3,4,5,6,6,5,4,3,3,2,3,4,3])
    group = np.array([1,2,13,1,2,13,14]+list(range(1,16))+list(range(1,7))+list(range(8,17))+list(range(1,16)))
    period = np.searchsorted([10,18,36,54],Z)
    return np.stack([(electroneg-1.65)/0.65,(radius-150.)/45.,(val-3.)/2.,(group-8.)/7.,(period-2.5)/2.,
                     (group<3)*1.,(group>12)*1.,np.maximum(0.,(group-8.)/4.)*(group<=12)],axis=1)

def descriptors(X):
    a,b = np.searchsorted(Z,X[:,:2]).T
    g = np.where(X[:,4]==16,6,np.where(X[:,4]==9,4+(X[:,2]==8),np.sum(X[:,2:5]==7,axis=1)))
    L = (X[:,5:6]-4.15)*3.
    xyz = X[:,6:].reshape(-1,5,3)
    x = xyz[:,2:,0]
    wa = np.prod(np.sin(np.pi*xyz[:,2:,1:])**2,axis=2)
    d1 = np.abs((x-xyz[:,0,0,None])%1.-0.5)
    d2 = np.abs((x-xyz[:,1,0,None])%1.-0.5)
    da = np.sum((1.-wa)*d1,axis=1)
    db = np.sum(wa*d2,axis=1)*2.
    de = np.sum((1.-wa)*(0.5-d2),axis=1)
    dc = np.sum(wa*(0.5-d1),axis=1)*2.
    dab = 2.*np.abs((xyz[:,1,0]-xyz[:,0,0])%1.-0.5)
    return a,b,g,np.column_stack([L,da,db,de,dc,dab])

def design(D):
    a,b,g,d = D
    f = elements()
    fa,fb = f[a],f[b]
    A = np.eye(52)[a]
    B = np.eye(52)[b]
    L = d[:,0:1]
    z = (fa[:,:,None]*fb[:,None,:]).reshape(len(g),64)
    charge = np.array([6,7,8,9,6,5,6])[g]
    delta = (fa[:,2]+fb[:,2])*2.+6.-charge
    feats = [A,B,z*0.11,np.abs(delta[:,None]-np.arange(-2,3))*0.12]
    for i in (0,1,2):
        feats.extend([A*fb[:,i,None]*0.09,B*fa[:,i,None]*0.09])
    for i in range(6):
        t = d[:,i:i+1]
        s = 0.38 if i==0 else 0.42
        feats.extend([A*t*s,B*t*s])
    return np.hstack(feats)

def local(D,idx):
    a,b,g,d = D
    v = d[idx]
    f = elements()
    z = (f[a[idx],2]+f[b[idx],2])[:,None]
    return a[idx],b[idx],np.hstack((v*np.array([0.54,1.6,2.,1.7,1.6,1.4]),z*0.36))

def profiles(D,y):
    a,b,g,d = D
    P = np.zeros((7,2,52,3))
    obs = np.column_stack((y,d[:,0],d[:,1]+d[:,2]))
    for j in range(7):
        i = np.flatnonzero(g==j)
        F = np.hstack((np.eye(52)[a[i]],np.eye(52)[b[i]]))
        M = F.T@F + 1.5*np.eye(104)
        T = obs[i]-obs[i].mean(axis=0)
        P[j] = np.linalg.solve(M,F.T@T).reshape(2,52,3)
    common = P.mean(axis=0)
    relative = P-common
    return np.hstack([common.transpose(1,0,2).reshape(52,6)*np.tile([0.9,0.7,1.0],2),
                      relative.transpose(2,1,0,3).reshape(52,42)*np.tile([1.65,0.47,0.42],14)])

def kernel(D,E,P):
    a,b,d = D
    c,e,v = E
    f = elements()*np.array([0.78,0.62,0.63,1.8,0.75,0.65,0.65,0.6])
    r = cdist(P,P,'sqeuclidean')
    fam = (f[:,None,3]==f[None,:,3]).astype(float)
    chem = (0.23*np.exp(-0.4*cdist(f,f,'sqeuclidean')) +
            0.41*np.exp(-0.23*r) + 0.24*np.exp(-0.78*r) + 0.12*fam)
    aa = a[:,None]==c[None,:]
    bb = b[:,None]==e[None,:]
    ka = chem[a[:,None],c[None,:]]
    kb = chem[b[:,None],e[None,:]]
    gp = np.exp(-0.5*cdist(d,v,'sqeuclidean'))
    K = 0.2+0.17*aa+0.17*bb
    K += 0.069*ka*kb + 0.014*(aa*kb+bb*ka)
    K += gp*(0.23+0.045*(ka+kb)+0.020*aa+0.020*bb)
    K += 0.01*np.outer(d[:,0],v[:,0])*(aa.astype(float)+bb)
    return K

def pairprior():
    counts = np.array([[0,3,0,0],[1,2,0,0],[2,1,0,0],[3,0,0,0],[1,1,1,0],[0,2,1,0],[0,2,0,1]],float)
    charge = np.array([6,7,8,9,6,5,6],float)
    d = counts[:,None]-counts[None,:]
    k = np.exp(-0.12*np.sum(d*d,axis=2)-0.22*(charge[:,None]-charge[None,:])**2)
    return 0.00045+0.0049*k

def pair_field(D,alpha):
    a,b,g,d = D
    acc = np.bincount((a*52+b)*7+g,weights=alpha,minlength=2704*7)
    return acc.reshape(2704,7)@pairprior()

def fit(X,y):
    D = descriptors(X)
    P = profiles(D,y)
    H = design(D)
    F = np.empty_like(H)
    blocks = []
    for g in range(7):
        idx = np.flatnonzero(D[2]==g)
        V = local(D,idx)
        K = kernel(V,V,P)
        K.flat[::len(K)+1] += 0.0016
        L = cholesky(K,lower=True)
        del K
        blocks.append((idx,L))
        F[idx] = solve_triangular(L,H[idx],lower=True)
    del H
    M = F.T@F
    M.flat[::len(M)+1] += 1.
    R = cholesky(M,lower=True)
    def invert(rhs):
        t = np.empty_like(y)
        for idx,L in blocks:
            t[idx] = solve_triangular(L,rhs[idx],lower=True,check_finite=False)
        c = cho_solve((R,True),F.T@t,check_finite=False)
        resid = t-F@c
        alpha = np.empty_like(y)
        for idx,L in blocks:
            alpha[idx] = solve_triangular(L,resid[idx],trans='T',lower=True,check_finite=False)
        return c,alpha
    a,b,g,d = D
    p = a*52+b
    def product(r):
        return r+pair_field(D,invert(r)[1])[p,g]
    op = LinearOperator((len(y),len(y)),matvec=product,dtype=float)
    adj = gmres(op,y,restart=11,maxiter=1,tol=0.,atol=0.)[0]
    c,alpha = invert(adj)
    return (c,alpha,P),D,len(X)

def predict(state,X):
    (c,alpha,P),T,n = state
    D = descriptors(X)
    a,b,g,d = D
    out = design(D)@c+pair_field(T,alpha)[a*52+b,g]
    for g in range(7):
        i = np.flatnonzero(D[2]==g)
        j = np.flatnonzero(T[2]==g)
        if len(i):
            out[i] += kernel(local(D,i),local(T,j),P)@alpha[j]
    return out
