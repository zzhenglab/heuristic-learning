import numpy as np
import re

def _graph(s):
    a = []
    g = []
    stack = []
    ring = {}
    p = -1
    for t in re.findall(r'Cl|Br|\[[^\]]+\]|[A-Za-z]|\d|\(|\)', s):
        if t == '(':
            stack.append(p)
        elif t == ')':
            p = stack.pop()
        elif t.isdigit():
            if t in ring:
                j = ring.pop(t)
                g[p].append(j)
                g[j].append(p)
            else:
                ring[t] = p
        else:
            if t.startswith('['):
                t = re.findall(r'Cl|Br|[A-Za-z]', t)[0]
            a.append(t)
            g.append([])
            j = len(a)-1
            if p >= 0:
                g[p].append(j)
                g[j].append(p)
            p = j
    return a, g

def _aryl(a, g, root, link):
    d = {root: 0}
    queue = [root]
    for j in queue:
        for k in g[j]:
            if k not in d and a[k] in ('c','n','o','s','b'):
                d[k] = d[j]+1
                queue.append(k)
    fused = float(len(d) > 6)
    e = -.14*fused
    ortho = 0.
    size = 0.
    polar = 0.
    for j in d:
        if a[j] == 'n':
            e += .7
            polar += .75
        if a[j] in ('o','s'):
            e -= .46
            polar += .55
        for k in g[j]:
            if k in d or k == link:
                continue
            atom = a[k]
            nb = [a[u] for u in g[k] if u != j]
            meta = d[j] == 2
            bulk = .65
            if atom == 'O':
                val = .18 if meta else -.84
                bulk = .75
            elif atom == 'N':
                val = 1.35 if nb.count('O') >= 2 else (-.25 if meta else -1.1)
                bulk = .9
            elif atom == 'F':
                val = .56 if meta else .12
                bulk = .25
            elif atom in ('Cl','Br','I'):
                val = .66 if meta else .42
                bulk = .68 if atom == 'Cl' else .83
            elif atom == 'C':
                if nb.count('F') >= 2:
                    val = .85 if meta else 1.
                    bulk = 1.
                elif 'O' in nb or 'N' in nb:
                    val = .76
                    bulk = .85
                else:
                    val = -.15 if meta else -.37
                    bulk = .65+.12*len(nb)
            elif atom == 'S':
                val = .9 if 'O' in nb else -.25
            else:
                val = .05
            e += val
            size += bulk
            if d[j] == 1:
                ortho += bulk
    if fused and any(len(g[k]) >= 3 for k in g[root] if k in d):
        ortho += .92
    return max(-1.4,min(1.5,e)), ortho, fused, size, polar

def _features(s, axis):
    a,g = _graph(s)
    root = -1
    link = -1
    if axis == 0:
        for j in range(len(a)):
            if a[j] == 'N':
                for k in g[j]:
                    if a[k] == 'C' and len(g[k]) == 2:
                        for u in g[k]:
                            if u != j:
                                root,link = u,k
    else:
        for j in range(len(a)):
            if a[j] == 'S' and len(g[j]) == 1:
                root,link = g[j][0],j
    aromatic = root >= 0 and a[root] in ('c','n','s','o')
    if aromatic:
        e,o,f,z,h = _aryl(a,g,root,link)
        if axis == 0:
            v = [.70*e, 1.07*o, .83*f, .19*z, .62*h, 0.]
            u = .29+.21*min(z,1.)+.28*f+.19*h
        else:
            v = [1.28+.18*e, .31*e, .49*o, .26*f,
                 .12*z, .36*h, 0.]
            u = .13+.073*min(z,1.)+.12*f+.12*h
    else:
        b = 0.
        benzyl = 0.
        if root >= 0:
            b = max(0.,len(g[root])-2.)
            benzyl = float(any(a[k] == 'c' for k in g[root]))
        if axis == 0:
            v = [-.13,.65*b,0.,0.,0.,1.2]
            u = .6
        else:
            v = [.31*benzyl,0.,.69*b,0.,0.,0.,.33*benzyl]
            u = .26+.09*b+.1*benzyl
    return v,u

def _domain(names, axis):
    f = [_features(s,axis) for s in names]
    x = np.array([r[0] for r in f],dtype=float)
    u = np.array([r[1] for r in f],dtype=float)
    k = x@x.T+np.diag(u)
    m = k.mean(axis=0)
    k = k-m[:,None]-m[None,:]+m.mean()
    scale = max(float(np.trace(k)/len(names)),1.e-9)
    return (names,x,u,m,scale), k/scale

def _cross(domain,s,axis):
    names,x,u,m,scale = domain
    f,_ = _features(s,axis)
    k = x@np.array(f,dtype=float)
    if s in names:
        j = names.index(s)
        k[j] += u[j]
    return (k-k.mean()-m+m.mean())/scale

def _energy(x):
    q = float(np.median(np.abs(x)))
    t = max(3.8*q,.045)
    return float(np.mean(np.minimum(x*x,t*t)))

def fit(rows):
    im = sorted(set(r[0] for r in rows))
    th = sorted(set(r[1] for r in rows))
    ca = sorted(set(r[2] for r in rows))
    ni,nt,nc = len(im),len(th),len(ca)
    y = np.empty((nc,ni,nt),dtype=float)
    for i,t,c,v in rows:
        y[ca.index(c),im.index(i),th.index(t)] = v
    di,ki = _domain(im,0)
    dt,kt = _domain(th,1)
    mu = y.mean(axis=(1,2))
    z = y-mu[:,None,None]
    ai = z.mean(axis=2)
    at = z.mean(axis=1)
    h = z-ai[:,:,None]-at[:,None,:]
    vh = max(_energy(h),.00015)
    vi = _energy(ai)
    vt = _energy(at)
    a = max(vi-vh/max(nt-1,1),.26*vi,.0007)
    b = max(vt-vh/max(ni-1,1),.26*vt,.0007)
    d = .43*vh+.00008
    noise = .59*vh*ni*nt/max((ni-1)*(nt-1),1)+.00018
    strength = (mu-mu.mean())/max(float(mu.std()),.12)
    strength = np.clip(strength,-2.1,2.1)
    gc = .43+.16*np.outer(strength,strength)+.59*np.eye(nc)
    l = (a*np.kron(ki,np.ones((nt,nt)))+
         b*np.kron(np.ones((ni,ni)),kt)+d*np.kron(ki,kt))
    ec,uc = np.linalg.eigh(gc)
    el,ul = np.linalg.eigh(l)
    rhs = uc.T@z.reshape(nc,ni*nt)@ul
    w = ec[:,None]/(ec[:,None]*np.maximum(el,0.)[None,:]+noise)
    alpha = (uc@(rhs*w)@ul.T).reshape(nc,ni,nt)
    state = (ca,di,dt,mu,alpha,float(a),float(b),float(d))
    return state,int(alpha.size+mu.size+3),0

def predict(state, imine, thiol, catalyst):
    ca,di,dt,mu,alpha,a,b,d = state
    j = ca.index(catalyst)
    x = _cross(di,imine,0)
    t = _cross(dt,thiol,1)
    w = alpha[j]
    return float(mu[j]+a*(x@w.sum(axis=1))+
                 b*(w.sum(axis=0)@t)+d*(x@w@t))
