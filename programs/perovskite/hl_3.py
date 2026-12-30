import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

def profiles(X,y,elements):
    a,b = np.searchsorted(elements,X[:,:2].astype(int)).T
    p = X[:,6:].reshape(-1,5,3)
    delta = p[:,0:2,None,:] - p[:,None,2:,:]
    r = np.sqrt(np.sum((delta-np.rint(delta))**2,axis=3))
    dev = np.max(np.abs(r - np.array([[np.sqrt(0.5)],[0.5]])),axis=(1,2))
    target = np.column_stack([y,(X[:,5]-4.1)*2,np.minimum(dev/0.185,1.0)])
    code = X[:,2:5] @ np.array([100,10,1])
    n = len(elements)
    eye = np.eye(n)
    z = np.column_stack([eye[a],eye[b]])
    blocks = []
    for k in np.unique(code):
        rows = code==k
        C = z[rows]
        T = target[rows]
        C = C - C.mean(axis=0)
        T = T - T.mean(axis=0)
        blocks.append(np.linalg.solve(C.T@C+1.5*np.eye(2*n),C.T@T))
    features = np.column_stack(blocks)
    left,s,right = np.linalg.svd(features,full_matrices=False)
    linear = left[:,:9] * (np.sqrt(2*n) * (s[:9]/s[0])**0.50)
    clusters = []
    for side,mirror in ((linear[:n],linear[n:]),(linear[n:],linear[:n])):
        sq = np.sum((side[:,None,:]-side[None,:,:])**2,axis=2)
        rev = np.sum((mirror[:,None,:]-mirror[None,:,:])**2,axis=2)
        dsq = sq + 0.38*rev
        gram = 1.2*side@side.T + 0.45*mirror@mirror.T + 15.0*np.exp(-dsq/5.8) + 6.0*np.exp(-dsq/1.65)
        H = np.eye(n) - np.ones((n,n))/n
        eigen,vec = np.linalg.eigh(H@gram@H)
        clusters.append(vec[:,-17:]*np.sqrt(np.maximum(eigen[-17:],0.0)))
    return np.row_stack(clusters)

def terms(X,features,elements):
    a,b,x,z,w = X[:,:5].astype(int).T
    g = 100*x + 10*z + w
    l = (X[:,5] - 4.1) / 0.3
    u = np.ones(len(X))
    keys = [g,a,b,100*g+a,100*g+b,100*a+b,
            100*np.minimum(a,b)+np.maximum(a,b),g,a,b]
    values = [u,u,u,0.53*u,0.53*u,0.20*u,0.16*u,0.30*l,0.19*l,0.19*l]
    def group(t):
        gr = t - np.select([t<10,t<19,t<37,t<55,t<72],[2,10,18,36,54],68)
        return np.where((t<19)&(gr>=3),gr+10,gr)
    ga, gb = group(a),group(b)
    charge = np.sum((X[:,2:5]==7)*1.0 - (X[:,2:5]==9)*1.0,axis=1)
    q = (charge-0.7)/1.5
    keys.extend([a,b,100*a+b,100*a+gb,100*ga+b,100*ga+gb,1000*g+20*ga+gb,
                 100*a+gb,100*ga+b])
    values.extend([0.51*q,0.51*q,0.13*q,0.16*u,0.16*u,0.21*u,0.11*u,
                   0.12*q,0.12*q])
    p = X[:,6:].reshape(-1,5,3)
    def dist(i,j):
        d = p[:,i] - p[:,j]
        return np.sqrt(np.sum((d-np.rint(d))**2,axis=1))
    def role(site,element,ref):
        r = np.column_stack([dist(site,j) for j in (2,3,4)])
        shift = (r - ref) / 0.2
        m = np.mean(shift,axis=1)
        s = np.max(np.abs(shift),axis=1)
        keys.extend([element,element,g,g,element,g])
        values.extend([0.55*m,0.20*s,0.35*m,0.15*s,0.2*s*s,0.22*s*s])
        for j in range(3):
            keys.extend([g,element])
            values.extend([0.15*shift[:,j],0.1*shift[:,j]])
    role(0,a,np.sqrt(0.5))
    role(1,b,0.5)
    dc = (dist(0,1)-np.sqrt(0.75))/0.15
    dx = (np.minimum(dist(2,3),np.minimum(dist(2,4),dist(3,4)))-np.sqrt(0.5))/0.2
    keys.extend([a,b,g,a,b,g,a,b,g])
    values.extend([0.23*dc,0.23*dc,0.23*dc,0.2*dx,0.2*dx,0.2*dx,0.05*l*l,0.05*l*l,0.1*l*l])
    ra = np.column_stack([dist(0,j) for j in (2,3,4)])
    rb = np.column_stack([dist(1,j) for j in (2,3,4)])
    dev = np.maximum(np.max(np.abs(ra-np.sqrt(0.5)),axis=1),np.max(np.abs(rb-0.5),axis=1))
    phase = np.minimum(dev/0.185,1)
    for t,h in ((a,gb),(b,ga)):
        keys.extend([100*g+t,100*t+h,100*t+h,100*g+t,t,t])
        values.extend([0.21*phase,0.13*phase,0.07*l,0.048*l,0.13*q*phase,0.13*l*phase])
    keys.extend([100*a+b,100*ga+gb,1000*g+20*ga+gb])
    values.extend([0.14*phase,0.23*phase,0.12*phase])
    yz = p[:,2:,1:] - p[:,1:2,1:]
    axis = np.argmin(np.sum((yz-np.rint(yz))**2,axis=2),axis=1)
    rows = np.arange(len(X))
    az = X[rows,2+axis].astype(int)
    kax = (0.5-rb[rows,axis])/0.20
    flat = (np.sqrt(0.5)-np.min(ra,axis=1))/0.21
    for t,D in ((a,(ra-np.sqrt(0.5))/0.2),(b,(rb-0.5)/0.2)):
        keys.extend([100*t+az,t,t,t,t,t,t,100*t+az])
        values.extend([0.086*phase,0.12*kax,0.19*flat,0.13*flat*flat,0.09*flat*l,
                       0.13*kax*flat,0.15*flat*q,0.08*l])
        for elem in (7,9,16):
            selected = (X[:,2:5]==elem)
            drive = np.sum((D-D.mean(axis=1,keepdims=True))*selected,axis=1)
            keys.extend([t,g])
            values.extend([0.09*drive,0.18*drive])
    keys.extend([g,g,g,g,g,100*ga+gb,100*ga+gb])
    values.extend([0.28*flat,0.23*kax,0.28*kax*flat,0.27*flat*flat,0.18*l*flat,0.1*flat,0.1*kax])
    aF = features[np.searchsorted(elements,a)]
    bF = features[len(elements)+np.searchsorted(elements,b)]
    for t,other in ((a,bF),(b,aF)):
        for v in other.T:
            keys.extend([t,t,100*g+t,t])
            values.extend([0.112*v,0.066*v*q,0.049*v,0.088*v*phase])
    for fa in aF[:,-6:].T:
        for fb in bF[:,-6:].T:
            h = fa*fb
            keys.extend([g,np.zeros(len(X),dtype=int)])
            values.extend([0.034*h,0.059*h])
    for t,other in ((a,bF),(b,aF)):
        for v in other[:,-8:].T:
            keys.append(t)
            values.append(0.043*l*v)
    for t,h in ((a,gb),(b,ga)):
        keys.extend([2000*g+20*t+h,100*t+h])
        values.extend([0.105*u,0.090*phase*q])
    fluor = 1.0 * (w==9)
    sulf = 1.0 * (w==16)
    bend = (q+0.15)**2 - 0.85
    for t in (100*a+b,100*a+gb,100*ga+b):
        keys.extend([t,t,t])
        values.extend([0.085*fluor,0.055*sulf,0.066*bend])
    return np.column_stack(keys) + 2000000*np.arange(len(keys)), np.column_stack(values)

def design(k,v,cols):
    j = np.searchsorted(cols,k)
    ok = (j<len(cols)) & (cols[np.minimum(j,len(cols)-1)]==k)
    i = np.nonzero(ok)[0]
    return csr_matrix((v[ok],(i,j[ok])),shape=(len(k),len(cols)))

def fit(X,y):
    elements = np.unique(X[:,:2]).astype(int)
    features = profiles(X,y,elements)
    k,v = terms(X,features,elements)
    cols = np.unique(k)
    F = design(k,v,cols)
    del k,v
    beta = lsqr(F,y-1.5,damp=0.25,atol=1e-8,btol=1e-8,iter_lim=275)[0]
    return ((beta,features),(cols,elements),0)

def predict(state,X):
    (beta,features),(cols,elements),count = state
    k,v = terms(X,features,elements)
    return 1.5 + design(k,v,cols) @ beta
