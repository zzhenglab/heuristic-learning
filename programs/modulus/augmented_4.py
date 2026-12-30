import numpy as np

def _periodic():
    z = np.arange(104)
    p = np.searchsorted([2,10,18,36,54,86,118],z)+1
    j = z-np.array([0,0,2,10,18,36,54,86])[p]
    g = np.where(j <= 2,j,np.where(p <= 3,j+10,
                 np.where(p <= 5,j,np.maximum(3,j-14))))
    g[2] = 18
    f = (p >= 6) & (j >= 3) & (j <= 16)
    block = np.where(f,3,np.where((g <= 2) | (z == 2),0,
                     np.where(g >= 13,1,2)))
    val = np.where(g >= 13,g-10,g)
    val[2] = 2
    bond = np.where(block == 1,np.minimum(val,8-val),
                    np.minimum(val,np.minimum(6,14-val)))
    pull = np.where(block == 1,(g-11)*np.sqrt(4./p),
                    np.where(block == 0,.62*val,1.5+.24*val))
    table = np.c_[.70*np.eye(19)[g,1:],.58*np.eye(8)[p,1:],
                  .57*np.eye(4)[block]]
    desc = np.c_[p/4.,g/14.,val/10.,bond/5.,pull/9.]
    return table,desc

def _raw(x):
    v = np.clip(x['v'],.01,1.e5)
    d = np.clip(x['d'],.01,1.e3)
    t = np.c_[np.log(v/17.),np.log(d[:,0]/2.55),
              np.log(d[:,3]/2.75),np.log(d[:,5]/2.95),
              np.log(d[:,11]/3.55),np.clip(v/17.-1.,-.99,4.)]
    return x['c'],v,d,t

def _features(x,w,h,assoc):
    c,v,d,t = _raw(x)
    table,desc = _periodic()
    prop = np.c_[desc,.70*w[:,0],1.4*w[:,1],2.8*h]
    m = c @ prop
    sd = np.sqrt(np.maximum(c @ (prop*prop)-m*m,0.))
    ranges = []
    for k in (4,5,7):
        a = prop[:,k]
        ranges.append(np.max(np.where(c > 0,a,-100.),axis=1)
                      -np.min(np.where(c > 0,a,100.),axis=1))
    chem = np.c_[c @ table,m,.85*sd,.28*np.column_stack(ranges),
                 .53*np.sum(c*c,axis=1),.42*np.max(c,axis=1),
                 .14*np.sum(c > 0,axis=1)]
    mean = c @ w
    e = t-mean
    av = np.exp(np.clip(w[:,0],-1.7,1.7))
    b = 2.302585*np.clip(h-.50*w[:,0],-.95,.95)
    lv = np.log(c @ av)
    kp = np.log(c @ (av*np.exp(b)))-lv
    km = lv-np.log(c @ (av*np.exp(-b)))
    ve = np.maximum(10.*desc[:,2],1.)
    bo = np.maximum(5.*desc[:,3],1.)
    en = desc[:,4]
    me = c @ en
    mb = c @ b
    mix = np.c_[.27*kp,.31*km,.24*(kp-km),
        .20*(np.log(c @ ve)-t[:,0]-1.5),
        .23*(np.log(c @ bo)-t[:,0]-1.2),
        .70*(c @ (w[:,0]*en)-mean[:,0]*me),
        .60*(c @ (b*en)-mb*me),
        .34*(lv-t[:,0]),
        .32*(c @ (b*w[:,0])-mb*mean[:,0]),
        .38*(c @ (en*bo)-(c @ bo)*me)]
    u = np.c_[1.35*t[:,0],1.55*t[:,1],
              2.15*e[:,0],2.65*e[:,1],1.75*e[:,2],
              1.35*e[:,3],1.25*e[:,4],
              t[:,0]-np.log(np.maximum(.15,1.+mean[:,5]))]
    rel = np.log(d)-np.log(v[:,None])/3.
    gap = np.maximum(0.,np.diff(np.log(d),axis=1))
    ls = np.log1p(14.*np.clip(x['s']/d,0.,3.))
    ll = np.log1p(10.*np.clip(1.-x['lo']/d,0.,1.))
    lu = np.log1p(10.*np.clip(x['hi']/d-1.,0.,3.))
    cn = np.sum(np.exp(-6.*np.maximum(0.,rel-rel[:,:1])),axis=1)
    clear = np.clip((x['lo'][:,1:]-x['hi'][:,:-1])/d[:,:-1],0.,1.)
    contacts = np.sum(1./(1.+np.exp(np.clip(13.*(rel-.10),-40.,40.))),
                      axis=1)
    coarse = np.c_[
        1.7*rel[:,0],1.6*rel[:,3],1.7*rel[:,5],1.8*rel[:,11],
        .40*np.log(cn/5.),1.65*np.max(gap,axis=1),
        1.15*np.max(gap[:,:5],axis=1),
        .44*np.mean(ls,axis=1),.29*ls[:,0],
        .24*np.mean(ll,axis=1),.24*np.mean(lu,axis=1),
        .24*np.max(ls,axis=1),.25*np.std(ls,axis=1),
        1.35*np.max(clear[:,3:],axis=1),
        .95*np.max(clear,axis=1),.13*(contacts-5.),
        .75*np.maximum(0.,-rel[:,0])]
    shape = np.c_[2.05*rel,.155*ls,.105*ll,.105*lu,.245*np.log1p(10.*gap)]
    return np.c_[c,.62*chem,c @ assoc,mix,.72*u,.73*coarse,.70*shape]

def _norm(a):
    return np.einsum('ij,ij->i',a,a)

def _dist(a,b,dot=None):
    if dot is None:
        dot = a @ b.T
    return np.maximum(_norm(a)[:,None]+_norm(b)[None,:]-2.*dot,0.)

def _rq(d):
    t = 1.+d
    return 1./(t*t)

def _kernel(a,b):
    ca,cb = a[:,:104],b[:,:104]
    ua,ub = a[:,178:186],b[:,178:186]
    q = ca @ cb.T
    uq = ua @ ub.T
    dc = _dist(ca,cb,q)
    du = _dist(ua,ub,uq)
    dp = _dist(a[:,104:178],b[:,104:178])
    dg = _dist(a[:,186:203],b[:,186:203])
    ds = _dist(a[:,203:],b[:,203:])
    k = 1.9*q*q+1.25*q*uq
    k += (.32+1.35*q)*_rq(.50*(ds+dg+.45*du))
    k += (.46+.90*q)*_rq(.54*(dp+du))
    k += .61*_rq(.53*(dp+.6*du+dg))
    k += .88*_rq(.43*(dc+du+dp+dg+ds))
    return k

def _linear(z):
    c = z[:,:104]
    polarity = 3.5*(z[:,137]+.65*z[:,145]-.22)
    vol = z[:,178:179]
    loose = np.maximum(vol-.20,0.)
    dense = np.maximum(-vol-.20,0.)
    return np.c_[np.ones(len(z)),2.1*c,1.15*c*vol,
                 c*polarity[:,None],.72*z[:,104:203],
                 2.*z[:,180:181]*z[:,133:149],
                 1.2*vol*z[:,186:203],1.8*loose*z[:,168:186],
                 1.8*dense*z[:,168:186]]

def _local(a,b):
    dp = _dist(a[:,104:178],b[:,104:178])
    dc = dp+_dist(a[:,:104],b[:,:104])
    du = _dist(a[:,178:186],b[:,178:186])
    dg = _dist(a[:,186:],b[:,186:])
    k = .40*_rq(1.08*(dc+du+dg))
    k += .19*_rq(1.85*(dc+.75*du))
    k += .14*_rq(1.58*(.25*dc+du+dg))
    k += .14*_rq(6.*dg+.5*dc+.8*du)
    k += .13*_rq(2.5*dp+.7*du+.8*dg)
    return k

def _embed(a,k):
    u,s,v = np.linalg.svd(a,full_matrices=False)
    return u[:,:k]*s[:k]

def fit(x,y):
    c,v,d,t = _raw(x)
    n = len(y)
    table,desc = _periodic()
    precision = np.linalg.inv(np.eye(104)+.95*(table @ table.T))
    gram = c.T @ c
    rel = gram.copy()
    np.fill_diagonal(rel,0.)
    rel = np.sqrt(rel/(rel.sum(axis=1,keepdims=True)+1.e-8))
    target = y-1.90+.50*t[:,0]
    w = np.linalg.solve(gram+.85*precision,c.T @ t)
    wt = np.minimum(1.,.27/(np.abs(t[:,0]-c @ w[:,0])+1.e-9))
    w = np.linalg.solve(c.T @ (wt[:,None]*c)+.85*precision,
                        c.T @ (wt[:,None]*t))
    h = np.linalg.solve(gram+2.4*precision,c.T @ target)
    for cut in (.18,.14):
        wt = np.minimum(1.,cut/(np.abs(target-c @ h)+1.e-9))
        h = np.linalg.solve(c.T @ (wt[:,None]*c)+2.4*precision,
                            c.T @ (wt*target))
    de = np.clip(target-c @ h,-.17,.17)
    pair = (c.T @ (de[:,None]*c))/np.sqrt(gram+.60)
    np.fill_diagonal(pair,0.)
    assoc = np.c_[.53*_embed(rel,7),1.20*_embed(pair,6)]
    z = _features(x,w,h,assoc)
    m = min(n,1280)
    rarity = np.sqrt(n/(104.*(np.sum(c,axis=0)+.75)))
    prob = .68+.32*(c @ rarity)
    rng = np.random.RandomState(3791)
    chosen = []
    novelty = np.ones(n)
    for i in range(0,m,128):
        pr = prob*novelty
        ids = rng.choice(n,min(128,m-i),replace=False,p=pr/pr.sum())
        chosen.extend(ids)
        prob[ids] = 0.
        ds = np.min(_dist(z,z[ids]),axis=1)
        novelty = np.minimum(novelty,.15+.85*np.sqrt(ds/(ds+.35)))
    order = np.concatenate((chosen,np.flatnonzero(prob > 0.)))
    z = z[order]
    target = target[order]
    base = _linear(z)
    p = base.shape[1]
    design = np.empty((n,p+m))
    design[:,:p] = base
    for i in range(0,n,320):
        j = min(i+320,n)
        design[i:j,p:] = _kernel(z[i:j],z[:m])
    reg = .105
    a = design.T @ design
    a[p:,p:] += reg*design[:m,p:]
    idx = np.arange(p+m)
    a[idx,idx] += np.where(idx < p,reg,.00055)
    rhs = design.T @ target
    coef = np.linalg.solve(a,rhs)
    scale = 1.+.50*np.clip(np.abs(z[:,178])-.20,0.,1.)
    for cut,power in ((.068,1.20),(.036,1.27),(.020,1.22),(.012,1.20)):
        err = np.abs(target-design @ coef)/scale
        bad = err > cut
        if np.any(bad):
            sqrt_down = np.sqrt(1.-(cut/err[bad])**power)
            rows = design[bad]
            rows *= sqrt_down[:,None]
            coef = np.linalg.solve(a-rows.T @ rows,
                                   rhs-rows.T @ (sqrt_down*target[bad]))
    residual = target-design @ coef
    return (w,h,assoc,coef,residual),(z,)

def predict(x,state):
    (w,h,assoc,coef,residual),(z,) = state
    q = _features(x,w,h,assoc)
    base = _linear(q)
    p = base.shape[1]
    m = len(coef)-p
    k = min(len(z),72)
    out = 1.90-.50*np.log(np.clip(x['v'],.01,1.e5)/17.)
    out += base @ coef[:p]
    diag = np.arange(k)
    for i in range(0,len(q),128):
        j = min(i+128,len(q))
        a = q[i:j]
        out[i:j] += _kernel(a,z[:m]) @ coef[p:]
        cross = _local(a,z)
        near = np.argpartition(-np.round(cross,11),k-1,axis=1)[:,:k]
        for r in range(j-i):
            ids = near[r]
            nn = z[ids]
            cov = _local(nn,nn)
            res = residual[ids]
            cov[diag,diag] += .17
            alpha = np.linalg.solve(cov,res)
            extra = 4.8*np.maximum(np.abs(res)-.08,0.)
            extra += 4.*np.maximum(np.abs(alpha)-.095,0.)
            if np.any(extra > 0.):
                cov[diag,diag] += extra
                alpha = np.linalg.solve(cov,res)
            out[i+r] += cross[r,ids] @ alpha
    return np.clip(out,-1.,3.2)
