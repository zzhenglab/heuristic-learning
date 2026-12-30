import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

_E = np.array([
    [3,1,2,.98,128,5.39,1,1],
    [4,2,2,1.57,96,9.32,2,2],
    [5,13,2,2.04,84,8.30,3,3],
    [11,1,3,.93,166,5.14,1,1],
    [12,2,3,1.31,141,7.65,2,2],
    [13,13,3,1.61,121,5.99,3,3],
    [14,14,3,1.90,111,8.15,4,4],
    [19,1,4,.82,203,4.34,1,1],
    [20,2,4,1.00,176,6.11,2,2],
    [21,3,4,1.36,170,6.56,3,3],
    [22,4,4,1.54,160,6.83,3,4],
    [23,5,4,1.63,153,6.75,3,5],
    [24,6,4,1.66,139,6.77,3,6],
    [25,7,4,1.55,139,7.43,2,4],
    [26,8,4,1.83,132,7.90,2,3],
    [27,9,4,1.88,126,7.88,2,3],
    [28,10,4,1.91,124,7.64,2,3],
    [29,11,4,1.90,132,7.73,1,2],
    [30,12,4,1.65,122,9.39,2,2],
    [31,13,4,1.81,122,6.00,3,3],
    [32,14,4,2.01,120,7.90,2,4],
    [33,15,4,2.18,119,9.79,3,5],
    [37,1,5,.82,220,4.18,1,1],
    [38,2,5,.95,195,5.69,2,2],
    [39,3,5,1.22,190,6.22,3,3],
    [40,4,5,1.33,175,6.63,4,4],
    [41,5,5,1.60,164,6.76,4,5],
    [42,6,5,2.16,154,7.09,4,6],
    [44,8,5,2.20,146,7.36,3,4],
    [45,9,5,2.28,142,7.46,3,4],
    [46,10,5,2.20,139,8.34,2,4],
    [47,11,5,1.93,145,7.58,1,2],
    [48,12,5,1.69,144,8.99,2,2],
    [49,13,5,1.78,142,5.79,1,3],
    [50,14,5,1.96,139,7.34,2,4],
    [51,15,5,2.05,139,8.61,3,5],
    [52,16,5,2.10,138,9.01,4,6],
    [55,1,6,.79,244,3.89,1,1],
    [56,2,6,.89,215,5.21,2,2],
    [57,3,6,1.10,207,5.58,3,3],
    [72,4,6,1.30,175,6.83,4,4],
    [73,5,6,1.50,170,7.55,5,5],
    [74,6,6,2.36,162,7.86,4,6],
    [75,7,6,1.90,151,7.83,4,7],
    [76,8,6,2.20,144,8.44,4,6],
    [77,9,6,2.20,141,8.97,3,4],
    [78,10,6,2.28,136,8.96,2,4],
    [79,11,6,2.54,136,9.23,1,3],
    [80,12,6,2.00,132,10.44,1,2],
    [81,13,6,1.62,145,6.11,1,3],
    [82,14,6,2.33,146,7.42,2,4],
    [83,15,6,2.02,148,7.29,3,5]
],dtype=float)

_AN = np.array([[3,0,0,0],[2,1,0,0],[1,2,0,0],
                [1,1,1,0],[0,3,0,0],[0,2,1,0],[0,2,0,1]],
               dtype=float)
_M = 52
_T = 7
_S = 364
_G = 18928

def _indices(X):
    ij = np.searchsorted(_E[:,0],X[:,:2])
    a = ij[:,0].copy()
    b = ij[:,1].copy()
    n = (X[:,2:5] == 7).sum(axis=1)
    f = X[:,4] == 9
    s = X[:,4] == 16
    c = np.where(s,6,np.where(f,5-2*(n == 1),
                 np.where(n == 0,4,3-n)))
    return a,b,c

def _bc(i,x,size):
    return np.bincount(i,weights=x,minlength=size)

def _center(g):
    x = g.mean(axis=0)
    h = g-x[:,None]-x[None,:]+x.mean()
    h = .5*(h+h.T)
    return h/max(np.trace(h)/len(h),1.e-12)

def _gram(x):
    z = x-x.mean(axis=0)
    return _center(z @ z.T)

def _corr(g):
    d = np.sqrt(np.maximum(np.diag(g),1.e-12))
    return g/d[:,None]/d[None,:]

def _matern(g,scale):
    d = np.diag(g)
    r = np.sqrt(np.maximum(d[:,None]+d[None,:]-2*g,0.))*scale
    return (1+r)*np.exp(-r)

def _prior():
    x = _E[:,1:]
    g = x[:,0]
    v = np.column_stack((
        x[:,1]/2.,x[:,2]/.42,x[:,3]/29.,
        x[:,4]/1.55,x[:,5]/1.6,x[:,6]/1.8,
        np.minimum(g,12-g)/4.,
        (g > 12)*1.2,(g <= 2)*1.3))
    p = _gram(v)
    t = np.abs(g[:,None]-g[None,:])
    return _center(.55*p+.45*np.exp(-t/1.45)+.28*_matern(p,2.))

def _additive(a,b,c,Y):
    mu = np.column_stack([_bc(c,v,_T) for v in Y.T])
    mu /= np.maximum(np.bincount(c,minlength=_T),1)[:,None]
    x = Y-mu[c]
    u = np.empty((_T,_M,2))
    v = np.empty_like(u)
    r = np.empty_like(x)
    for k in range(_T):
        mask = c == k
        i = a[mask]
        j = b[mask]
        z = x[mask]
        w = np.ones(len(i))
        for it in range(2):
            h = _bc(i*_M+j,w,_M*_M).reshape(_M,_M)
            d = np.r_[h.sum(axis=1),h.sum(axis=0)]
            mat = np.diag(d+.65)
            mat[:_M,_M:] = h
            mat[_M:,:_M] = h.T
            rhs = np.column_stack([
                np.r_[_bc(i,w*t,_M),_bc(j,w*t,_M)]
                for t in z.T])
            sol = la.solve(mat,rhs,assume_a='pos',check_finite=False)
            err = z-sol[i]-sol[_M+j]
            if it == 0:
                w = 1/np.sqrt(1+(err[:,0]/.62)**4+(err[:,1]/.30)**4)
        u[k] = sol[:_M]
        v[k] = sol[_M:]
        r[mask] = err
    return mu,u,v,r

def _response_kernel(R,other):
    w,U = la.eigh(other+.12*np.eye(_M),check_finite=False)
    w = np.maximum(w,0.)
    sm = (U*(w/(w+2.2))) @ U.T
    p = (R @ sm) @ R.transpose(0,2,1)
    z = _center(p.sum(axis=0))
    d = np.sqrt(.5+.5*np.maximum(np.diag(z),0.))
    return _center(z/d[:,None]/d[None,:])

def _element_kernel(base,own,other,ge,gl):
    g = .26*base+.29*own+.09*other+.25*ge+.11*gl
    s = .50*own+.31*ge+.19*gl
    m = .30*_matern(g,1.63)+.22*_matern(s,1.08)
    l = .14*g+.14*ge+.055*gl
    return _center(m+l+.105*np.eye(_M))+.015*np.eye(_M)

def _loo_smooth(obs,mask,K,lam):
    size = K.shape[0]
    shape = obs.shape
    m = mask.reshape(-1,size)
    z = obs.reshape(-1,size)
    prior = lam*la.inv(K,check_finite=False)
    mat = prior[None,:,:]+m[:,:,None]*np.eye(size)[None,:,:]
    inv = np.linalg.inv(mat)
    y = np.einsum('ijk,ik->ij',inv,z)
    lever = np.diagonal(inv,axis1=1,axis2=2)*m
    pred = (y-lever*z)/np.maximum(1-lever,1.e-8)
    return pred.reshape(shape)

def _lattice_prediction(L,mask,A,B,pc):
    z = L.reshape(_T,-1)
    m = mask.reshape(_T,-1)
    g = _corr((z @ z.T)/np.maximum(m @ m.T,1.))
    w,v = la.eigh(g,check_finite=False)
    cl = _corr((v*np.maximum(w,.025)) @ v.T)
    K = .26*pc+.66*cl+.08*np.eye(_T)
    c = _loo_smooth(z.T,m.T,K,.18).T.reshape(_T,_M,_M)
    b = _loo_smooth(L,mask,B+.08*np.eye(_M),.24)
    a = _loo_smooth(L.transpose(0,2,1),mask.transpose(0,2,1),
                    A+.08*np.eye(_M),.24).transpose(0,2,1)
    return .10*(.48*c+.26*a+.26*b)

def _kernels(a,b,c,u,v,r):
    prior = _prior()
    e1 = _gram(u[:,:,0].T)
    e2 = _gram(v[:,:,0].T)
    l1 = _gram(u[:,:,1].T)
    l2 = _gram(v[:,:,1].T)
    f1 = .67*e1+.33*l1
    f2 = .67*e2+.33*l2
    h1 = .40*prior+.50*f1+.10*f2
    h2 = .40*prior+.50*f2+.10*f1
    cnt = np.maximum(np.bincount(c,minlength=_T),1)
    sig = np.sqrt(_bc(c,np.minimum(r[:,0]**2,.90),_T)/cnt)
    sig = np.clip(.80*sig+.20*.22,.105,.45)
    idx = (c*_M+a)*_M+b
    count = _bc(idx,np.ones(len(a)),_G)
    den = np.maximum(count,1.)
    yr = np.clip(r[:,0]/sig[c],-3.,3.)
    lr = np.clip(r[:,1]/.10,-3.,3.)
    R = (_bc(idx,yr,_G)/den).reshape(_T,_M,_M)
    L = (_bc(idx,lr,_G)/den).reshape(_T,_M,_M)
    p1 = _response_kernel(R,h2)
    p2 = _response_kernel(R.transpose(0,2,1),h1)
    q1 = _response_kernel(L,h2)
    q2 = _response_kernel(L.transpose(0,2,1),h1)
    A = _element_kernel(prior,f1,f2,p1,q1)
    B = _element_kernel(prior,f2,f1,p2,q2)
    z = np.concatenate((u[:,:,0],v[:,:,0]),axis=1)
    ce = _corr(z @ z.T)
    z = R.reshape(_T,-1)
    cr = _corr(z @ z.T)
    an = _AN/3.
    ds = np.abs(_AN[:,None,:]-_AN[None,:,:]).sum(axis=2)
    charge = _AN @ np.array([3.,2.,1.,2.])
    dq = charge[:,None]-charge[None,:]
    pc = .20+.40*np.exp(-.21*ds-.13*dq*dq)+.40*_corr(an @ an.T)
    C = .30*pc+.27*ce+.39*cr+.04*np.eye(_T)
    mask = (count > 0).astype(float).reshape(_T,_M,_M)
    lp = _lattice_prediction(L,mask,A,B,pc)
    return A,B,C,sig,lp

def _shell(pos,center,length,ref):
    raw = pos[:,2:]-pos[:,center:center+1]
    rel = np.abs(raw-np.rint(raw))
    dx = rel[:,:,0]
    yz = (rel[:,:,1:]**2).sum(axis=2)
    yz0 = .25*(rel[:,:,1:] > .25).sum(axis=2)
    x0 = .5*(ref*ref-yz0 > .125)
    d0 = np.sqrt(yz+dx*dx)
    d1 = np.sqrt(yz+(1-dx)**2)
    nominal = np.sqrt(yz0+(1-x0)**2)
    s = length[:,None]/.255
    ratio = np.exp((ref-d0)*s)+np.exp((ref-d1)*s)
    ratio /= 1+np.exp((ref-nominal)*s)
    effective = .255*np.log(ratio.mean(axis=1))
    shifts = .255*np.log(ratio)
    contrast = shifts[:,0]-shifts[:,2]
    angle = 2*np.pi*(raw[:,:,0]-x0)
    movement = .5-.5*np.cos(angle)
    occ = movement.mean(axis=1)
    side = yz0 == .25
    planar = (movement*side).sum(axis=1)/np.maximum(side.sum(axis=1),1)
    polar = np.abs(np.sin(angle).mean(axis=1))*length/(2*np.pi)
    return effective,contrast,occ,(ref-d0)*length[:,None],planar,polar

def _distortion(x):
    pos = x[:,1:].reshape(-1,5,3)
    length = x[:,0]
    rel = pos[:,1:]-pos[:,:1]
    d = (rel-.5*np.rint(2*rel))*length[:,None,None]
    da = d[:,1:]
    db = da-d[:,:1]
    ab = np.sqrt((d[:,0]**2).sum(axis=1))
    ax = np.sqrt((da**2).sum(axis=2))
    bx = np.sqrt((db**2).sum(axis=2))
    ae,ac,ao,ash,ap,au = _shell(pos,0,length,.7071067811865476)
    be,bc,bo,bsh,bp,bu = _shell(pos,1,length,.5)
    q = np.column_stack((
        ab,ax.mean(axis=1),bx.mean(axis=1),
        ax.max(axis=1),bx.max(axis=1),
        ash.mean(axis=1),bsh.mean(axis=1),
        ash.max(axis=1),bsh.max(axis=1),
        ax[:,0]-ax[:,2],bx[:,0]-bx[:,2]))
    q = np.arcsinh(q/.145)
    xx = pos[:,[2,2,3]]-pos[:,[3,4,4]]
    xx -= np.rint(xx)
    xdist = np.sqrt((xx*xx).sum(axis=2)).min(axis=1)
    asep = rel[:,0]-np.rint(rel[:,0])
    adist = np.sqrt((asep**2).sum(axis=1))
    xxshort = (.7071067811865476-xdist)*length
    abshort = (.8660254037844386-adist)*length
    r = np.arcsinh(np.column_stack((ae,be,ac,bc,xxshort,abshort))/.19)
    amp0 = np.sqrt((q[:,:3]**2).mean(axis=1))
    amp = np.sqrt(amp0**2+.21*(r[:,0]**2+r[:,1]**2+r[:,4]**2))
    phase = .5*(ap+bp)
    common = np.column_stack((
        .022*q,.022*r[:,2:4],.032*r[:,4:],
        .060*ao,.060*bo,.012*amp**2,
        .045*(ap-bp),.036*phase,
        .022*np.arcsinh(au/.12),.022*np.arcsinh(bu/.12)))
    return common,amp,r[:,:2],phase

def _valence(a,b,c):
    q = (_AN @ np.array([3.,2.,1.,2.]))[c]
    low = q-_E[a,6]-_E[b,6]
    high = q-_E[a,7]-_E[b,7]
    mid = .5*(low+high)
    mix1 = q-_E[a,6]-_E[b,7]
    mix2 = q-_E[a,7]-_E[b,6]
    group = _E[:,1]
    val = np.where(group > 10,group-10,group)
    excess = val[a]+val[b]-q
    return np.column_stack((
        .024*np.tanh(mid/1.35),
        .031*np.exp(-.72*high**2),
        .021*np.exp(-.72*low**2),
        .015*np.logaddexp(0.,high),
        .014*np.logaddexp(0.,-low),
        .018*np.exp(-.87*mix1**2),
        .018*np.exp(-.87*mix2**2),
        .030*np.exp(-1.12*excess**2),
        .020*np.tanh(excess/1.25),
        .013*np.logaddexp(0.,-excess),
        .017*np.exp(-.85*(excess-3.)**2),
        .016*np.exp(-.85*(excess-5.)**2),
        .013*np.exp(-.85*(excess-6.)**2),
        .013*np.exp(-.85*(excess-8.)**2)))

def _design(a,b,c,x,lengths,sig):
    lm,ua,vb,lp = lengths
    la0 = ua[c,a]
    lb0 = vb[c,b]
    dl = x[:,0]-lm[c]
    res = dl-la0-lb0
    h = 2.7*np.tanh(res/.27)
    t = 2.8*np.tanh(dl/.85)
    surprise = 2.7*np.tanh((res-lp[c,a,b])/.205)
    d,amp,r,phase = _distortion(x)
    common = np.column_stack((
        .080*h,.045*np.abs(h),.025*h*t,
        .025*amp*h,.046*surprise,.019*np.abs(surprise),
        .038*h*phase,.025*surprise*phase,
        d,_valence(a,b,c)))
    features = []
    for role,z in enumerate((la0,lb0)):
        l = 2.9*np.tanh((dl-z)/.70)
        e = r[:,role]
        f = np.column_stack((
            np.full(len(a),.47),.145*l,common,
            .059*(l*l-.62),.035*l*np.abs(l),
            .030*l*h,.021*l*amp,.016*l*surprise,
            .023*np.sin(2.15*l),.023*np.cos(2.15*l),
            .043*e,.019*e*l,.048*phase*l))
        features.append(f)
    pair = sig[c,None]*np.column_stack((
        .755*np.sqrt(1-.24*phase**2),.190*h,.143*t,
        .146*amp,.102*surprise,.370*phase))
    return features,pair

def _design_matrix(a,b,c,features):
    n,p = features[0].shape
    off = np.arange(p)
    i = (c*_M+a)[:,None]*p+off
    j = (_S+c*_M+b)[:,None]*p+off
    indices = np.hstack((i,j)).astype(np.int32).ravel()
    data = np.hstack(features).ravel()
    indptr = np.arange(n+1,dtype=np.int32)*(2*p)
    return sp.csr_matrix((data,indices,indptr),shape=(n,2*_S*p))

def _operators(A,B,C):
    I = np.eye(_M)
    site = np.stack((.27+.63*A+.33*I,.27+.63*B+.33*I))
    cat = .70*C+.20+.10*np.eye(_T)
    return site,cat,.5*(A+B)

def _site_map(z,site,cat,D):
    h = z.reshape(2,_T,_M,-1)
    h = site[:,None,:,:] @ h
    t = (cat @ h.reshape(2,_T,-1)).reshape(2,_S,-1)
    t[:,:,1:] = t[:,:,1:] @ D
    return t.reshape(2,_T,_M,-1)

def _principal(C):
    e,v = la.eigh(C,check_finite=False)
    return np.sqrt(max(e[-1],0.))*v[:,-1]

def _pair_map(x,A,B,C,sym,exchange,modes,u):
    y = A @ x @ B.T
    if modes is not None:
        am,bm,ad,bd = modes
        y[0] = ad @ x[0] @ bd.T
    y[0] *= 1.225-exchange
    y[0] += exchange*(sym @ (x[0]+x[0].transpose(0,2,1)) @ sym.T)
    out = (C @ y.reshape(len(x),_T,-1)).reshape(len(x),_G)
    if modes is not None:
        z = (u @ x[0].reshape(_T,-1)).reshape(_M,_M)
        extra = am @ z @ bm.T-ad @ z @ bd.T
        out[0] += (1.225-exchange)*(u[:,None,None]*extra).ravel()
    return out

def _gather_pair(idx,pair,alpha):
    z = np.stack([_bc(idx,alpha*q,_G) for q in pair.T])
    return z.reshape(-1,_T,_M,_M)

def _exchange(idx,w,alpha,diag,A,B,C,sym,old,modes,u):
    z = _bc(idx,alpha*w,_G).reshape(1,_T,_M,_M)
    p = _pair_map(z,A,B,C,sym,old,modes,u)[0]
    p += _bc(idx,alpha*diag/np.maximum(w,.01),_G)
    m = (np.bincount(idx,minlength=_G)>0).reshape(_T,_M,_M)
    both = m & m.transpose(0,2,1) & (~np.eye(_M,dtype=bool))[None]
    r = np.clip(p.reshape(_T,_M,_M),-2.5,2.5)*both
    rho = np.sum(r*r.transpose(0,2,1))/max(np.sum(r*r),1.e-12)
    return .72*old+.28*1.225*np.clip(1.12*rho,.045,.57)

def _basis(a,b,c,w,A,B,C):
    ea,va = la.eigh(A,check_finite=False)
    eb,vb = la.eigh(B,check_finite=False)
    ec,vc = la.eigh(C,check_finite=False)
    v = ec[:,None,None]*ea[None,:,None]*eb[None,None,:]
    sel = np.argsort(v.ravel())[-208:]
    k,i,j = np.unravel_index(sel,v.shape)
    f = va[:,i][a]*vb[:,j][b]*vc[:,k][c]
    f *= np.sqrt(np.maximum(v.ravel()[sel],0.))
    f *= w[:,None]
    return np.ascontiguousarray(f.T)

def _moment(h,eff,axis,e,U):
    n = len(e)
    z = np.moveaxis(h,axis,0).reshape(n,-1)
    d = np.moveaxis(eff,axis,0).reshape(n,-1).sum(axis=1)
    S = z @ z.T
    S *= d.sum()/max(np.trace(S),1.e-12)
    prior = .30*d.mean()
    den = np.sqrt(.57*d+.43*np.diag(S)+prior)
    G = (S+prior*np.eye(n))/den[:,None]/den[None,:]
    L = U*np.sqrt(np.maximum(e,1.e-10))
    M = L @ G @ L.T
    return .5*(M+M.T)

def _blend(M,N,rate):
    return (1-rate)*M+rate*N*(np.trace(M)/max(np.trace(N),1.e-12))

def _interaction_moments(A,B,C,idx,w,alpha,scale,rate,crate,split):
    ea,va = la.eigh(A,check_finite=False)
    eb,vb = la.eigh(B,check_finite=False)
    ec,vc = la.eigh(C,check_finite=False)
    z = _bc(idx,w*alpha*scale,_G).reshape(_T,_M,_M)
    t = va.T @ z @ vb
    t = (vc.T @ t.reshape(_T,-1)).reshape(_T,_M,_M)
    eigen = np.maximum(ec[:,None,None]*ea[None,:,None]*eb[None,None,:],0.)
    h = t*np.sqrt(eigen)
    eff = eigen/(eigen+.135)
    A = _blend(A,_moment(h,eff,1,ea,va),rate)
    B = _blend(B,_moment(h,eff,2,eb,vb),rate)
    pc = _moment(h,eff,0,ec,vc)
    pc = _blend(_corr(pc),pc,.22)
    C = (1-crate)*C+crate*pc
    modes = None
    if split:
        am = _moment(h[-1:],eff[-1:],1,ea,va)
        bm = _moment(h[-1:],eff[-1:],2,eb,vb)
        ad = _moment(h[:-1],eff[:-1],1,ea,va)
        bd = _moment(h[:-1],eff[:-1],2,eb,vb)
        modes = (_blend(A,am,.20),_blend(B,bm,.20),
                 _blend(A,ad,.31),_blend(B,bd,.31))
    return A,B,C,modes

def _feature_stats(W,features):
    s = (W @ np.ones(W.shape[1])).reshape(2,_S,-1)
    count = s[:,:,:1]/.47
    mu = s[:,:,1:]/np.maximum(count,1.)
    gr = []
    for i,f in enumerate(features):
        z = f[:,1:]
        g = z.T @ z-mu[i].T @ (mu[i]*count[i])
        gr.append(.5*(g+g.T)/_S)
    return mu,gr

def _feature_moments(W,alpha,stats,site,cat,D,rate):
    mu,gr = stats
    z = (W @ alpha).reshape(2,_S,-1)
    g = z[:,:,1:]-(z[:,:,:1]/.47)*mu
    ec,vc = la.eigh(cat,check_finite=False)
    result = []
    sites = []
    cats = []
    for i in range(2):
        L = la.cholesky(D[i],lower=True,check_finite=False)
        e,v = la.eigh(L.T @ gr[i] @ L,check_finite=False)
        U = L @ v
        f = (g[i] @ U).reshape(_T,_M,-1)
        es,vs = la.eigh(site[i],check_finite=False)
        t = (vc.T @ (vs.T @ f).reshape(_T,-1)).reshape(f.shape)
        k = np.maximum(ec[:,None]*es[None,:],0.)
        h = t*np.sqrt(k)[:,:,None]
        ex = k[:,:,None]*np.maximum(e,0.)[None,None,:]
        eff = ex/(ex+.011)
        pa = _moment(h,eff,1,es,vs)
        pa *= np.trace(site[i])/max(np.trace(pa),1.e-12)
        sites.append(pa)
        cats.append(_corr(_moment(h,eff,0,ec,vc)))
        d = eff.sum(axis=(0,1))
        h = h.reshape(_S,-1)
        S = h.T @ h
        S *= np.clip(d.sum()/max(np.trace(S),1.e-12),.45,2.4)
        prior = 7.+.28*d.mean()
        den = np.sqrt(.72*d+.28*np.maximum(np.diag(S),0.)+prior)
        H = (S+prior*np.eye(len(e)))/den[:,None]/den[None,:]
        q,V = la.eigh(H,check_finite=False)
        T = U @ V
        M = (T*(1-rate+rate*np.clip(q,.22,3.5))) @ T.T
        result.append(.49*(M+M.T)+.02*np.eye(len(e)))
    return np.stack(result),np.stack(sites),.5*(cats[0]+cats[1])

def _dispersion(alpha,noise,a,b,c):
    z = alpha**2*noise
    z = np.minimum(z,5.*max(z.mean(),1.e-12))
    z /= max(z.mean(),1.e-12)
    out = np.ones(len(z))
    for idx,n,prior in ((a,_M,145.),(b,_M,145.),(c,_T,650.)):
        cnt = np.bincount(idx,minlength=n)
        var = (_bc(idx,z,n)+prior)/(cnt+prior)
        out *= var[idx]
    return np.clip(out**.75,.52,2.15)

def _precondition(a,b,c,features,H,site,cat,tau):
    rank = 4
    small = []
    for f in features:
        w,v = la.eigh(f.T @ f,check_finite=False)
        small.append(f @ v[:,-rank:])
    UT = _design_matrix(a,b,c,small)
    U = UT.T.tocsr()
    k = U.shape[0]
    D = np.empty((k+len(H),k+len(H)),order='F')
    D[:k,:k] = (U @ UT).toarray()
    ic = la.inv(cat,check_finite=False)
    for i in range(2):
        sl = slice(i*rank*_S,(i+1)*rank*_S)
        inv = np.kron(ic,la.inv(site[i],check_finite=False))
        D[sl,sl] += tau*np.kron(inv,np.eye(rank))
    D[k:,:k] = (U @ H.T).T
    D[k:,k:] = H @ H.T+tau*np.eye(len(H))
    fac = la.cho_factor(D,lower=True,overwrite_a=True,check_finite=False)

    def apply(z):
        r = np.concatenate((U @ z,H @ z))
        t = la.cho_solve(fac,r,overwrite_b=True,check_finite=False)
        return z-(UT @ t[:k]+H.T @ t[k:])

    return apply

def _solve(mul,pre,y,diag,start,steps):
    if start is None:
        x = np.zeros_like(y)
        r = y.copy()
    else:
        x = start.copy()
        r = y-mul(x)-diag*x
    z = pre(r)
    p = z.copy()
    rz = np.dot(r,z)
    tol = max(np.dot(y,y)*1.e-20,1.e-28)
    for it in range(steps):
        if rz <= tol:
            break
        q = mul(p)+diag*p
        denom = np.dot(p,q)
        if denom <= 1.e-30:
            break
        alpha = rz/denom
        x += alpha*p
        r -= alpha*q
        z = pre(r)
        new = np.dot(r,z)
        p = z+(new/rz)*p
        rz = new
    return x

def fit(X,y):
    a,b,c = _indices(X)
    x = np.array(X[:,5:],dtype=float,copy=True)
    mu,u,v,r = _additive(a,b,c,np.column_stack((y,x[:,0])))
    A,B,C,sig,lp = _kernels(a,b,c,u,v,r)
    means = mu[:,0].copy()
    lengths = (mu[:,1].copy(),u[:,:,1].copy(),v[:,:,1].copy(),lp)
    features,pair = _design(a,b,c,x,lengths,sig)
    WT = _design_matrix(a,b,c,features)
    W = WT.T.tocsr()
    stats = _feature_stats(W,features)
    D = np.stack([np.eye(features[0].shape[1]-1)]*2)
    site,cat,sym = _operators(A,B,C)
    exchange = .225
    modes = None
    axis = _principal(C)
    idx = (c*_M+a)*_M+b
    H = _basis(a,b,c,pair[:,0],A,B,C)
    pre = _precondition(a,b,c,features,H,site,cat,.012)
    noise = (.164*sig[c])**2
    noise *= 1+.11*(pair[:,1]/(.190*sig[c]))**2
    noise *= 1+.14*(pair[:,3]/(.146*sig[c]))**2

    def mul(z):
        t = _site_map(W @ z,site,cat,D)
        out = WT @ t.ravel()
        q = _pair_map(_gather_pair(idx,pair,z),A,B,C,sym,exchange,modes,axis)
        return out+np.einsum('ij,ji->i',pair,q[:,idx])

    target = y-means[c]
    diag = noise
    alpha = _solve(mul,pre,target,diag,None,138)
    score = np.abs(alpha)*sig[c]*.387
    weights = 1+np.minimum(20.,np.maximum(score-1.90,0.)**2)
    scale = weights**(-.25)
    rounds = ((.50,.64,.59,82),(.44,.59,.53,78),
              (.37,.51,.44,76),(.29,.43,.35,103))
    for it,(rate,crate,drate,steps) in enumerate(rounds):
        if it == 1:
            noise = noise*_dispersion(alpha,noise,a,b,c)
        exchange = _exchange(idx,pair[:,0],alpha,diag,A,B,C,sym,
                             exchange,modes,axis)
        D,ps,pc = _feature_moments(W,alpha,stats,site,cat,D,drate)
        A,B,C,modes = _interaction_moments(A,B,C,idx,pair[:,0],
                                           alpha,scale,rate,crate,it >= 2)
        axis = _principal(C)
        base,task,sym = _operators(A,B,C)
        site = .35*base+.35*site+.30*ps
        cat = .30*task+.34*cat+.36*pc
        diag = noise*weights
        alpha = _solve(mul,pre,target,diag,alpha,steps)
        scale = weights**(-.08)
    params = (alpha,A,B,C,sig,means,lengths,D,site,cat,exchange,modes)
    buffers = (a,b,c,x)
    return params,buffers,int(len(y))

def predict(state,X):
    params,buffers,retained_rows = state
    alpha,A,B,C,sig,means,lengths,D,site,cat,exchange,modes = params
    a,b,c,x = buffers
    f,pair = _design(a,b,c,x,lengths,sig)
    wt = _design_matrix(a,b,c,f)
    t = _site_map(wt.T @ alpha,site,cat,D)
    idx = (c*_M+a)*_M+b
    h = _pair_map(_gather_pair(idx,pair,alpha),A,B,C,.5*(A+B),
                  exchange,modes,_principal(C))
    i,j,k = _indices(X)
    ff,p = _design(i,j,k,X[:,5:],lengths,sig)
    g = (k*_M+i)*_M+j
    out = means[k]+np.sum(t[0,k,i]*ff[0],axis=1)
    out += np.sum(t[1,k,j]*ff[1],axis=1)
    out += np.sum(p*h[:,g].T,axis=1)
    return out
