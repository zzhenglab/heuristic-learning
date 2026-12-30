import numpy as np

def _mul(a, b):
    return np.einsum('ij,jk->ik',a,b)

def _table():
    z = np.arange(104)
    r = 1+np.searchsorted([2,10,18,36,54,86],z)
    j = z-np.array([0,0,2,10,18,36,54,86])[r]
    f = (r >= 6) & (j >= 3) & (j <= 17)
    g = np.where(r >= 6,np.where(f,3,j-14*(j > 17)),j)
    g = np.where((r <= 3) & (j >= 3),j+10,g)
    g = np.where(z == 2,18,np.maximum(g,1))
    b = np.where(f,3,np.where(g <= 2,0,np.where(g <= 12,1,2)))
    val = np.where(g > 12,g-10,g)
    bond = np.where(g > 12,np.minimum(val,8-val),
                    np.where(g <= 2,g,np.minimum(g,12-g)))
    q = (g-1)/16.+np.maximum(4-r,0)*np.maximum(g-12,0)/15.
    q = np.where(z == 1,.83,q)
    e = np.c_[r,g,val,bond,q,(b == 1)*np.maximum(0,1-((g-7.)/5.)**2),
              np.maximum(g-12,0),(g <= 2)+0.]
    cat = np.c_[np.eye(18)[g-1],np.eye(7)[r-1],np.eye(4)[b]]
    return e,cat

def _calibrate(c, u, y, cat):
    gram = c.T @ c
    p = gram.copy()
    np.fill_diagonal(p,0.)
    p = np.sqrt(p)
    p /= np.sqrt((p*p).sum(1,keepdims=True)+1.e-12)
    eye = np.eye(104)
    affinity = p @ p.T
    transform = np.linalg.cholesky(.81*eye+.19*affinity)
    prior = np.linalg.inv(eye+.43*cat[:,:18] @ cat[:,:18].T
                          +.15*cat[:,18:] @ cat[:,18:].T+.30*affinity)
    mu = u.mean(0)
    size = mu+np.linalg.solve(gram+1.4*prior,c.T @ (u-mu))
    target = np.c_[y+3.*u[:,0]/np.log(10.),y]
    base = target.mean(0)
    z = target-base
    coef = np.linalg.solve(gram+3.3*prior,c.T @ z)
    error = z-c @ coef
    cw = c.T/np.sqrt(1.+(error[:,0]/.24)**2)
    coef = base+np.linalg.solve(cw @ c+3.3*prior,cw @ z)
    return np.c_[size,coef],transform

def _sites(x, d):
    f = []
    eq = []
    for key in ('lo','hi'):
        t = np.log(np.clip(x[key],.2,100.))
        gap = np.diff(t,axis=1)
        f.extend((np.log(np.exp(8.*np.minimum(t[:,:1]-t,0.)).sum(1)),
                  gap[:,:6].max(1),gap[:,5:].max(1)))
        eq.append((1./(1.+(gap/.0045)**2)).mean(1))
    left = np.maximum((d-x['lo'])/d,0.)
    right = np.maximum((x['hi']-d)/d,0.)
    ratio = np.clip((x['s']/d)**2/(left*right+1.6e-5),0.,1.)
    asym = (right-left)/(right+left+.015)
    f.extend((ratio[:,:5].mean(1),ratio.mean(1),
              asym[:,:6].mean(1),asym.std(1)))
    rep = 1./(1.+(np.diff(np.log(d),axis=1)/.0045)**2)
    disp = np.arcsinh(90.*x['s']/d)
    f.extend(eq)
    f.extend((rep[:,:6].mean(1),rep[:,6:].mean(1),
              disp[:,:5].mean(1),disp[:,5:].mean(1)))
    return np.column_stack(f)

def _maps(x, y=None, calib=None, transform=None, center=None, scale=None):
    c = x['c']
    d = np.clip(x['d'],.2,100.)
    ld = np.log(d)
    l = np.log(np.clip(x['v'],.1,1000.))/3.
    u = np.c_[l,ld[:,0],ld[:,:4].mean(1),ld[:,4:9].mean(1)]
    e,cat = _table()
    if calib is None:
        calib,transform = _calibrate(c,u,y,cat)
    e = np.c_[e,calib]
    m = _mul(c,e)
    sd = np.sqrt(np.maximum(_mul(c,e*e)-m*m,1.e-12))
    low = []
    high = []
    for j in (4,8,12,13):
        low.append(np.where(c > 0,e[:,j],100.).min(1))
        high.append(np.where(c > 0,e[:,j],-100.).max(1))
    h = np.c_[m[:,:12],sd[:,:12],low[0],high[0],low[1],high[1],
              (c*c).sum(1),-(c*np.log(np.maximum(c,1.e-12))).sum(1)]
    strength = np.c_[m[:,12:],sd[:,12:],low[2],high[2],low[3],high[3]]
    t = np.sqrt(np.maximum(_mul(c,cat),0.))
    catmap = np.c_[_mul(.49*np.sqrt(c)+.56*c,transform),
                   .59*t[:,:18],.32*t[:,18:25],.29*t[:,25:]]
    shape = ld-l[:,None]
    gap = np.diff(ld,axis=1)
    a = np.arcsinh(8.*x['s']/d)
    b = np.arcsinh(6.*(d-x['lo'])/d)
    w = np.arcsinh(6.*(x['hi']-d)/d)
    rel = np.minimum(ld[:,:1]-ld,0.)
    summary = np.c_[
        gap[:,:4].max(1),gap[:,3:8].max(1),gap[:,7:].max(1),(gap*gap).sum(1),
        np.log(np.exp(6.*rel).sum(1)),np.log(np.exp(16.*rel).sum(1)),
        shape[:,:4].mean(1),shape[:,4:9].mean(1),a[:,:4].mean(1),a.mean(1),
        b[:,:6].mean(1),w[:,:6].mean(1),
        np.log(np.clip(x['lo'][:,0],.2,100.))-l,
        np.log(np.clip(x['hi'][:,0],.2,100.))-l]
    vol = _mul(c,np.exp(3.*np.clip(calib[:,:1],-2.,3.)))[:,0]
    phys = np.c_[np.log(np.maximum(vol,1.e-8))-3.*l,
                 np.log(.25+m[:,2])-3.*l,np.log(.35+m[:,3])-3.*l,
                 m[:,12]-3.*l/np.log(10.),low[2]-3.*l/np.log(10.),
                 m[:,13]-1.65*(l-m[:,8])]
    t = np.c_[h,strength,u,u-m[:,8:12],shape,a,b,w,_sites(x,d),summary,phys]
    if center is None:
        center = t.mean(0)
        scale = np.maximum(t.std(0),.008)
    t = np.clip((t-center)/scale,-4.8,4.8)
    chemistry = np.c_[catmap,np.sqrt(.43/30.)*t[:,:30],
                      np.sqrt(.19/8.)*t[:,30:38]]
    g = t[:,38:].copy()
    g[:,:4] *= np.sqrt(.41/4.)
    g[:,4:8] *= np.sqrt(.28/4.)
    g[:,8:24] *= np.sqrt(.36/16.)
    g[:,24:72] *= np.sqrt(.24/48.)
    g[:,72:82] *= np.sqrt(.080/10.)
    g[:,82:88] *= np.sqrt(.045/6.)
    g[:,88:102] *= np.sqrt(.24/14.)
    g[:,102:] *= np.sqrt(.17/6.)
    return calib,transform,center,scale,np.ascontiguousarray(chemistry),g

def _norms(c, g):
    return np.stack([np.einsum('ij,ij->i',t,t) for t in (c,g,g[:,8:88])])

def _distance(p, a, b):
    d = a[:,None]+b[None,:]-2.*p
    np.maximum(d,0.,out=d)
    return d

def _kernel(a, b, c, g, u, v):
    p = a @ c.T
    h = b @ g.T
    dc = _distance(p,u[0],v[0])
    dg = _distance(h,u[1],v[1])
    r = np.sqrt(2.05*dc+2.47*dg)
    k = .54*(1.+r)*np.exp(-r)
    pair = p/np.sqrt(.75+u[0,:,None])/np.sqrt(.75+v[0,None,:])
    k += (.30+.32*p+.12*p*pair)/(1.+.78*dg)
    k += .26/(1.+.72*dc)
    k += .23/(1.+.30*dc+.44*dg)**2
    k += .39*p+.24*h
    k += 7.*b[:,:1]*g[None,:,0]
    ds = _distance(b[:,8:88] @ g[:,8:88].T,u[2],v[2])
    k += (.076+.113*p)/(1.+8.7*ds+.24*dc)
    return k

def _factor(k):
    n = len(k)
    for i in range(0,n,256):
        j = min(i+256,n)
        if i:
            k[i:,i:j] -= k[i:,:i] @ k[i:j,:i].T
        a = np.linalg.cholesky(k[i:j,i:j].astype(np.float64))
        inv = np.linalg.solve(a,np.eye(j-i)).astype(np.float32)
        k[i:j,i:j] = inv
        if j < n:
            k[j:,i:j] = k[j:,i:j] @ inv.T

def _solve(k, y, forward=False):
    u = y.copy()
    n = len(y)
    for i in range(0,n,256):
        j = min(i+256,n)
        u[i:j] = k[i:j,i:j] @ (u[i:j]-k[i:j,:i] @ u[:i])
    if forward:
        return u
    for i in reversed(range(0,n,256)):
        j = min(i+256,n)
        u[i:j] = k[i:j,i:j].T @ (u[i:j]-k[j:,i:j].T @ u[j:])
    return u

def fit(x, y):
    calib,transform,center,scale,c,g = _maps(x,y)
    n = len(y)
    bias = y.mean()
    z = y-bias
    design = np.c_[np.ones(n),c,g]
    trend = design @ np.linalg.solve(
        design.T @ design+.35*np.eye(design.shape[1]),design.T @ z)
    noise = .096*np.exp(np.clip(-1.85*trend,-1.,1.4))
    cf = c.astype(np.float32)
    gf = g.astype(np.float32)
    norms = _norms(cf,gf)
    k = np.empty((n,n),dtype=np.float32)
    for i in range(0,n,96):
        j = min(i+96,n)
        k[i:j,:j] = _kernel(cf[i:j],gf[i:j],cf[:j],gf[:j],
                            norms[:,i:j],norms[:,:j])
    k.flat[::n+1] += noise
    _factor(k)
    alpha = _solve(k,z)
    score = np.abs(alpha)*np.sqrt(noise)
    residual = noise*alpha
    excess = np.maximum(np.abs(residual)-.032*np.sqrt(noise/.096),0.)
    z -= np.sign(residual)*np.minimum(1.75*excess,.95*np.abs(residual))
    alpha = _solve(k,z)
    cut = .105
    if n > 384:
        cut = max(cut,np.partition(score,n-385)[n-385])
    ix = np.flatnonzero(score > cut)
    if len(ix):
        delta = noise[ix]*((score[ix]/.088)**2.65-1.)
        v = np.zeros((n,len(ix)),dtype=np.float32)
        for a in range(0,len(ix),48):
            b = min(a+48,len(ix))
            t = (ix[a]//256)*256
            v[ix[a:b],np.arange(a,b)] = 1.
            v[t:,a:b] = _solve(k[t:,t:],v[t:,a:b],True)
        z[ix] -= np.linalg.solve(v.T @ v+np.diag(1./delta),alpha[ix])
        alpha = _solve(k,z)
    return (calib,bias,alpha),(transform,center,scale,c,g)

def predict(x, state):
    (calib,bias,alpha),(transform,center,scale,c,g) = state
    a,b = _maps(x,None,calib,transform,center,scale)[-2:]
    out = np.empty(len(a))
    norms = _norms(c,g)
    qa = np.zeros((48,a.shape[1]))
    qb = np.zeros((48,b.shape[1]))
    for i in range(0,len(a),48):
        j = min(i+48,len(a))
        m = j-i
        qa[:m] = a[i:j]
        qb[:m] = b[i:j]
        k = _kernel(qa,qb,c,g,_norms(qa,qb),norms)
        out[i:j] = bias+np.einsum('ij,j->i',k[:m],alpha)
    return out
