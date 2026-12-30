import numpy as np

def keys(X):
    return 15*(3*X[:,0]+X[:,2])+X[:,3],X[:,1]

def kernels():
    t = np.arange(180)
    l,b,h,g,r = [1.*(v[:,None]==v[None,:]) for v in
                 (t//45,(t//15)%3,t%15,(t//5)%3,t%5)]
    m = (1200+160*l+85*b+130*h+90*g+90*r+42*l*b+42*l*h+45*l*g+20*l*r+
         28*b*h+38*b*g+18*b*r+24*l*b*h+22*l*b*g+10*l*b*r)
    p = 95+16*l+15*h+12*g+8*r+7*l*h+10*l*g+6*l*r
    d = b*(28+14*h+14*g+8*r)
    pair = l*b*(18+17*g+9*r+7*h)
    return m,p,d,pair

def fit(X,y):
    i,j = keys(X)
    power = np.array([0.92,0.69,0.88])[X[:,2]]
    z = 30.+30.*(((np.maximum(y,0.)+0.25)/30.)**power-1.)/power
    avg = np.bincount(i,z,minlength=180)/np.maximum(np.bincount(i,minlength=180),1)
    e = z-avg[i]
    ae = np.bincount(j,e,minlength=22)/np.maximum(np.bincount(j,minlength=22),1)
    f = np.zeros((180,22))
    obs = np.zeros((180,22),dtype=bool)
    obs[i,j] = True
    f[i,j] = e-0.85*ae[j]
    f[i,j] -= (f.sum(axis=1)/np.maximum(obs.sum(axis=1),1))[i]
    eye = np.eye(22)
    center = eye-1./22.
    q = f.T@f
    q = 0.25*eye+0.75*q/np.maximum(np.trace(q)/22.,1.e-8)
    base = (np.arange(180)//15)%3
    group = np.arange(180)//15
    qb = np.stack((q,q,q))
    qc = qb[np.arange(12)%3]
    for step in range(10):
        raw = np.zeros_like(qc)
        for x,seen,v in zip(f,obs,group):
            a = qc[v,seen,:]
            b = np.linalg.solve(a[:,seen]+0.18,a)
            pred = b.T@x[seen]
            raw[v] += np.outer(pred,pred) + qc[v]-a.T@b
        raw = center@raw@center
        sums = raw.reshape(4,3,22,22).mean(axis=0)
        total = sums.mean(axis=0)
        scale = np.maximum(np.trace(total)/22.,1.e-8)
        q = 0.05*eye+0.95*total/scale
        qb = 0.45*q + 0.55*(0.05*eye+0.95*sums/scale)
        qc = 0.65*qb[np.arange(12)%3]+0.35*(0.06*eye+0.94*raw/scale)
    qc = 0.14*eye+0.86*qc
    uc = np.linalg.cholesky(qc)
    q = 0.20*eye+0.80*q
    qb = 0.15*eye+0.85*qb
    u = np.linalg.cholesky(q)
    ub = np.linalg.cholesky(qb)
    m,p,d,pair = kernels()
    k = p[i[:,None],i[None,:]]
    k *= q[j[:,None],j[None,:]]
    k += d[i[:,None],i[None,:]]*qb[base[i,None],j[:,None],j[None,:]]
    k += pair[i[:,None],i[None,:]]*qc[group[i,None],j[:,None],j[None,:]]
    k += m[i[:,None],i[None,:]]
    k.flat[::len(y)+1] += 24.
    a = np.linalg.solve(k,z)
    w = np.zeros((180,22))
    w[i,j] = a
    intercept = m@w.sum(axis=1)
    effects = p@w@u
    local = d@np.sum(w[:,:,None]*ub[base],axis=1)
    joint = pair@np.sum(w[:,:,None]*uc[group],axis=1)
    return ((intercept,effects,u,local,ub,joint,uc),(),0)

def predict(state,X):
    intercept,effects,u,local,ub,joint,uc = state[0]
    i,j = keys(X)
    z = intercept[i]+np.sum(effects[i]*u[j],axis=1)
    z += np.sum(local[i]*ub[X[:,2],j],axis=1)
    z += np.sum(joint[i]*uc[i//15,j],axis=1)
    power = np.array([0.92,0.69,0.88])[X[:,2]]
    out = 30.*np.maximum(1.+power*(z-30.)/30.,0.)**(1./power)
    return np.clip(out-0.1,0.,100.)
