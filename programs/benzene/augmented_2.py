import numpy as np

def _dot(a,b):
    return np.sum(a*b,axis=0)

def _len(a):
    return np.sqrt(np.maximum(_dot(a,a),1.e-24))

def _unit(a):
    return a/_len(a)

def _angle(a,b):
    return np.arccos(np.clip(_dot(a,b),-1.,1.))

def _x(a,b):
    return np.cross(a,b,axis=0)

def _n(a):
    return np.roll(a,-1,axis=-2)

def _put(cols,a,w):
    cols.append(w*np.sum(a,axis=0))

def _poly(q,c):
    n = q.shape[2]
    idx = np.arange(36)
    typ = idx//6
    edge = ((typ==0)|(typ==5)).astype(int)
    rot = np.arange(12)[:,None]
    rev = (rot>=6).astype(int)
    group = 6*typ+(rot+(1-2*rev)*(idx%6)-rev*edge)%6
    odd = ((typ==3)|(typ==4)).astype(int)
    if len(c):
        u = q.reshape(36,n)[group[:6].T.copy()].reshape(36,6*n)
        y = np.zeros(6*n)
    else:
        u = q.reshape(36,n)[group.T.copy()]
        u *= (1-2*rev*odd).T[:,:,None]
    factors = np.array([1.,.71,1.,.92,1.05,1.05])
    scales = [0.,0.,.16,.0048,.00024]
    decays = [0.,0.,.55,1.30,1.50]
    p = [[a,b] for a in range(0,36,6) for b in range(a,36)]
    t = [[a,b,k] for a,b in p for k in range(b,36)]
    v = ([0,6,7,12,13,18,19,24,25,30],[0,5,6,12,18,24,30,35])
    z = [[a,b,k,l] for s in v for a in s for b in s if b>=a
         for k in s if k>=b for l in s if l>=k]
    blocks = []
    off = 0
    for rows in [p,t,z]:
        ids = np.array(rows)
        ids = ids[np.sum(ids>=24,axis=1)%2==0]
        d = ids.shape[1]
        orbit = np.sort(group[:,ids],axis=2)
        code = orbit[:,:,0]
        for j in range(1,d):
            code = 37*code+orbit[:,:,j]
        ids = ids[np.unique(np.min(code,axis=0),return_index=True)[1]]
        pos = np.sort(2*(ids%6)+edge[ids],axis=1)
        gap = 12+pos[:,0]-pos[:,-1]
        for j in range(1,d):
            gap = np.maximum(gap,pos[:,j]-pos[:,j-1])
        span = .5*(12-gap)
        if d==3:
            order = np.argsort(span)
            ids,span = ids[order],span[order]
        w = .5*scales[d]*np.prod(factors[ids//6],axis=1)
        w *= np.exp(-decays[d]*np.maximum(span-.5,0.))
        if len(c):
            w *= c[off:off+len(ids)]
            off += len(ids)
            shift = edge[ids[:,0]]
            if d==4:
                shift = np.any(ids%6==1,axis=1).astype(int)
            ri = 6*(ids//6)+(shift[:,None]-ids-edge[ids])%6
            ri = np.sort(ri,axis=1)
            rw = w*np.prod(1-2*odd[ids],axis=1)
            same = np.all(ri==ids,axis=1)
            ids = np.concatenate((ids,ri[~same]))
            w = np.concatenate((w+rw*same,rw[~same]))
            ix = ids.T
            if d==2:
                A = np.zeros((6,36))
                A[ix[0]//6,ix[1]] = w
                y += np.sum(u[::6]*(A@u),axis=0)
            elif d==3:
                A = np.zeros((4,36,36))
                A[ix[0]//6,ix[1],ix[2]] = w
                for j in range(4):
                    for a,b in [(6*j,24),(24,36)]:
                        x = u[a:b]
                        y += u[6*j]*np.sum(x*(A[j,a:b,a:b]@x),axis=0)
            else:
                x = ids.reshape(-1,2)
                k,i = np.unique(36*x[:,0]+x[:,1],return_inverse=True)
                A = np.zeros((len(k),len(k)))
                A[i[::2],i[1::2]] = w
                x = u[k//36]*u[k%36]
                y += np.sum(x*(A@x),axis=0)
        else:
            x = u[ids[:,0]]*u[ids[:,1]]
            for j in range(2,d):
                x *= u[ids[:,j]]
            block = np.sum(x,axis=1)*w[:,None]
            if d==3:
                blocks.append(block[span<=1.])
                blocks.append(block[(span>1.)&(span<=2.)])
                blocks.append(block[span>2.])
            else:
                blocks.append(block)
    if len(c):
        return np.sum(y.reshape(6,n),axis=0)
    return blocks

def _features(X,coef):
    c = X[:,:6,:].T.copy()
    h = X[:,6:,:].T.copy()
    right = _n(c)-c
    left = np.roll(c,1,axis=1)-c
    ch = h-c
    r = _unit(right)
    l = _unit(left)
    v = _unit(ch)
    normal = _unit(_x(l,r))
    other = _n(normal)
    cc = _len(right)-1.4
    hc = _len(ch)-1.09
    s = -np.expm1(-2.05*cc)/(.025*2.05)
    t = -np.expm1(-1.95*hc)/(.029*1.95)
    alpha = _angle(l,r)
    beta = _angle(l,v)
    gamma = _angle(r,v)
    ideal = 2.*np.pi/3.
    a0 = (alpha-ideal)/.05
    a = (2.*alpha-beta-gamma)/.15
    b = (beta-gamma)/.15
    z0 = _dot(normal,v)/.11
    d0 = _dot(r,_x(normal,other))/.10
    pi = _unit(_x(l-v,r-v))
    pi2 = _n(pi)
    pyr = _dot(pi,v)
    pyr2 = _n(pyr)
    cross = pyr*pyr2
    den = np.sqrt(np.maximum((1.-pyr*pyr)*(1.-pyr2*pyr2),1.e-12))
    cospi = (_dot(pi,pi2)+cross)/den
    sinpi = _dot(r,_x(pi,pi2))/den
    bond = np.exp(-2.15*cc)
    z = 3.*pyr/.11
    d = sinpi*np.sqrt(2.*bond/np.maximum(1.+cospi,1.e-8))/.10
    q = np.stack([s,t,a,b,z,d])
    blocks = _poly(q,coef[3:])
    linear = .16*np.sum(q[:3],axis=1)
    strain = np.stack([np.sum(x,axis=0) for x in
                       [s*s,t*t,a0*a0+b*b,z0*z0+d0*d0]],axis=1)
    ex = []
    for u in [s,t,a]:
        _put(ex,u*u*u,.0025)
        _put(ex,u*u*u*u*u,.000013)
    for u in [s,t,a,b,z,d]:
        u2 = u*u
        _put(ex,u2*u2*u2,.0000012)
    for i in range(4):
        for j in range(i+1):
            ex.append(.000024*strain[:,i]*strain[:,j])

    near = np.roll(s,1,axis=0)
    _put(ex,a0*a0,.16)
    _put(ex,a0*(s+near),.045)
    _put(ex,a0*t,.035)
    _put(ex,a0*_n(a0),.04)
    bl = (beta-ideal)/.085
    br = (gamma-ideal)/.085
    bl2 = bl*bl
    br2 = br*br
    _put(ex,bl2+br2,.09)
    _put(ex,bl2*bl+br2*br,.004)
    _put(ex,bl2*bl2+br2*br2,.00025)
    _put(ex,near*bl2+s*br2,.004)
    _put(ex,near*near*bl+s*s*br,.003)
    _put(ex,t*(bl2+br2),.003)
    _put(ex,t*(near*bl+s*br),.002)
    defect = (2.*np.pi-alpha-beta-gamma)/.006
    _put(ex,defect,.16)
    _put(ex,defect*defect,.00065)
    _put(ex,defect*defect*defect,.000006)
    for u in [a,t,s+near]:
        _put(ex,defect*u,.005)
        _put(ex,defect*u*u,.00025)
    _put(ex,defect*b*b,.00045)
    _put(ex,defect*b*(s-near),.00026)
    _put(ex,z0*z0,.13)
    _put(ex,z0*_n(z0),.055)
    _put(ex,d0*(z0-_n(z0)),.075)
    _put(ex,bond*cross,85.)
    _put(ex,bond*(pyr*pyr+pyr2*pyr2),32.)
    _put(ex,bond*(1.-_dot(pi,pi2)),45.)
    _put(ex,cross*(a+_n(a)),2.5)
    _put(ex,cross*(t+_n(t)),1.5)

    nr = _unit(_x(r,v))
    nl = _unit(_x(v,l))
    orb = (bond*(_dot(pi,pi2)+2.8*cross)-1.)/.055
    for j in range(4):
        _put(ex,orb*np.roll(orb,j,axis=0),.030/(1.+.5*j))
    _put(ex,orb*(a+_n(a)),.014)
    _put(ex,orb*(t+_n(t)),.008)
    _put(ex,orb*orb*orb,.0015)
    twists = [
        200.*(1.-_dot(normal,other)),
        200.*(1.-_dot(nr,_n(nl))),
        100.*(2.-_dot(nr,other)-_dot(normal,_n(nl))),
        200.*(1.-_dot(pi,pi2))
    ]
    for u in twists:
        _put(ex,u,.085)
        _put(ex,u*s,.005)
        _put(ex,u*(a+_n(a)),.0035)
        _put(ex,u*(t+_n(t)),.0015)
        _put(ex,u*u,.00032)
        _put(ex,u*u*s,.000022)
        _put(ex,u*u*u,.000002)

    pairs = [
        (c,c,[2],2.425,3.6,3.,.060),
        (c,c,[3],2.800,3.3,1.,.065),
        (c,h,[1,-1],2.162,3.9,2.,.072),
        (c,h,[2,-2],3.412,3.5,.3,.095),
        (c,h,[3],3.890,3.2,.1,.090),
        (h,h,[1],2.490,4.0,1.2,.115),
        (h,h,[2],4.313,3.3,.035,.125),
        (h,h,[3],4.980,3.0,.012,.100)
    ]
    for f,g,offsets,ref,rate,amp,width in pairs:
        terms = []
        for j in offsets:
            dist = _len(f-np.roll(g,-j,axis=1))
            dr = dist-ref
            u = dr/width
            e = np.expm1(-rate*dr)
            u2 = u*u
            terms.append(np.stack([e,ref/dist-1.,u,u2,u2*u,u2*u2]))
        val = np.sum(np.stack(terms),axis=0)
        for j,w in enumerate([amp,2.,.08,.014,.0012*min(1.,amp),
                              .00009*min(1.,amp)]):
            _put(ex,val[j],w)

    coll = []
    for x in [s,t]:
        avg = np.mean(x,axis=0)
        for u in [s*s,t*t,a*a,b*b,z*z,d*d,s*near,z*_n(z),
                  d*_n(d),d*(z-_n(z)),a*_n(a),b*_n(b),
                  t*_n(t),a*(s+near),b*(s-near)]:
            coll.append(.0012*avg*np.sum(u,axis=0))
    for j in range(1,4):
        adj = np.roll(orb,j,axis=0)+np.roll(orb,-j,axis=0)
        _put(coll,orb*orb*adj,.0008/j)
    op = _n(orb)
    om = np.roll(orb,1,axis=0)
    _put(coll,orb*op*om,.00065)
    _put(coll,orb*np.roll(orb,3,axis=0)*(op+om),.0004)
    _put(coll,orb*_n(op)*np.roll(om,1,axis=0),.00024)
    hh = (_len(h-_n(h))-2.49)/.115
    rep = 10.*(np.expm1(-.46*hh)+.46*hh)
    for u in [s,t+_n(t),a+_n(a),b-_n(b)]:
        _put(coll,u*rep,.0009)
    if len(coef):
        tail = np.stack(ex+coll)
        return blocks+coef[:3]@linear+coef[-len(tail):]@tail
    blocks[0] = np.concatenate([linear,blocks[0]])
    blocks.append(np.stack(ex))
    blocks.append(np.stack(coll))
    fs = s*(1.-.05125*s)
    ft = .92*t*(1.-.05655*t)
    force = fs*r+np.roll(fs,1,axis=0)*l+ft*v
    fc = np.sum(_dot(force,force),axis=0)
    return blocks,np.column_stack((strain,fc))

def _components(f,sizes,y,strain):
    n = len(y)
    m = len(sizes)
    base = .016**2
    p = np.linalg.inv(f.T@f+base*np.eye(n))
    p -= 1./(n*base)
    p = .5*(p+p.T)
    fp = f@p
    h = fp@f.T
    h2 = (.5*(h+h.T))**2
    u = p@y
    moments = (f@u)**2
    G = np.repeat(np.eye(m),sizes,axis=1)
    d = strain/np.maximum(np.mean(strain,axis=0),1.e-12)
    tail = np.mean(d[:,:4],axis=1)**3
    d = np.column_stack((np.ones(n),d-1.,tail/np.mean(tail)-1.))
    S = np.zeros((m+7,m+7))
    rhs = np.zeros(m+7)
    S[:m,:m] = G@h2@G.T
    S[:m,m:] = base*(G@(fp*fp)@d)
    S[m:,:m] = S[:m,m:].T
    S[m:,m:] = base*base*(d.T@((p*p)@d))
    rhs[:m] = G@moments
    rhs[m:] = base*(d.T@(u*u))
    prior = np.array([1.,.42,.26,.12,.22,.55,.30,
                      1.,.16,.18,.10,.10,.10,.07])
    reg = np.array([6.,6.,8.,8.,8.,6.,5.,
                    .5,45.,45.,60.,60.,55.,40.])
    theta = np.linalg.solve(S+np.diag(reg),rhs+reg*prior)
    gains = np.clip(theta[:m],.14*prior[:m],4.)
    gains[0] = 1.
    noise = np.clip(theta[m],.08,8.)
    slopes = np.clip(theta[m+1:]/noise,0.,.8)
    rel = np.clip(1.+d[:,1:]@slopes,.35,4.)
    obs = base*noise*rel/np.mean(rel)
    var = np.repeat(gains,sizes)
    expected = np.maximum(h2@var+(fp*fp)@obs,1.e-15)
    info = np.minimum(var*np.diag(h)**2/expected,1.)
    score = moments/expected
    start = sizes[0]
    for size in sizes[1:]:
        stop = start+size
        t = score[start:stop]
        r = .96*info[start:stop]
        kurt = (size+2)*np.sum(t*t)/max(np.sum(t)**2,1.e-12)
        odds = np.clip((kurt/3.-.84)/(.12+.8281*np.mean(r*r)),.18,5.5)
        lo = 1.-.91*r
        hi = 1.+.91*odds*r
        ratio = odds*(hi/lo)**1.5*np.exp(-.5*t*(1./lo-1./hi))
        var[start:stop] *= .09+.91*(1.+odds)/(1.+ratio)
        start = stop
    return var,obs

def fit(X,y):
    groups,strain = _features(X,())
    sizes = [len(g) for g in groups]
    f = np.concatenate(groups,axis=0)
    mu = np.mean(f,axis=1)
    f -= mu[:,None]
    center = np.mean(y)
    target = y-center
    variance,noise = _components(f,sizes,target,strain)
    weighted = f*variance[:,None]
    kernel = f.T@weighted+np.diag(noise)
    rhs = np.column_stack((target,np.ones(len(y))))
    sol = np.linalg.solve(kernel,rhs)
    offset = np.sum(sol[:,0])/np.sum(sol[:,1])
    coef = weighted@(sol[:,0]-offset*sol[:,1])
    return (coef,center+offset-coef@mu),len(coef)+1,0

def predict(state,X):
    coef,intercept = state
    return intercept+_features(X,coef)
