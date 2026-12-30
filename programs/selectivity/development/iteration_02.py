import numpy as np
import re

def _graph(s):
    a = []
    g = []
    stack = []
    ring = {}
    p = -1
    for t in re.findall(r'Cl|Br|\[[^\]]+\]|[A-Za-z]|\d|\(|\)',s):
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
                t = re.findall(r'Cl|Br|[A-Za-z]',t)[0]
            a.append(t)
            g.append([])
            j = len(a)-1
            if p >= 0:
                g[p].append(j)
                g[j].append(p)
            p = j
    return a,g

def _aryl(a,g,root,link):
    d = {root:0}
    queue = [root]
    for j in queue:
        for k in g[j]:
            if k not in d and a[k] in ('c','n','o','s','b'):
                d[k] = d[j]+1
                queue.append(k)
    fused = float(len(d)>6)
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
    if fused and any(len(g[k])>=3 for k in g[root] if k in d):
        ortho += .92
    return max(-1.4,min(1.5,e)),ortho,fused,size,polar

def _features(s,axis):
    a,g = _graph(s)
    root = -1
    link = -1
    if axis == 0:
        for j in range(len(a)):
            if a[j] == 'N':
                for k in g[j]:
                    if a[k]=='C' and len(g[k])==2:
                        for u in g[k]:
                            if u != j:
                                root,link = u,k
    else:
        for j in range(len(a)):
            if a[j]=='S' and len(g[j])==1:
                root,link = g[j][0],j
    aromatic = root>=0 and a[root] in ('c','n','s','o')
    q = 0.
    if aromatic:
        e,o,f,z,h = _aryl(a,g,root,link)
        if axis == 0:
            v = [.43*e,.82*o,.67*f,.23*z,.55*h,0.]
            u = .40+.09*min(z,1.)+.25*f+.15*h
        else:
            q = 1.+.072*e-.055*o
            v = [1.+.035*e,.13*e,.29*o,.2*f,.06*z,.23*h,0.]
            u = .043+.012*min(z,1.)+.07*f+.08*h
    else:
        b = 0.
        benzyl = 0.
        if root>=0:
            b = max(0.,len(g[root])-2.)
            benzyl = float(any(a[k]=='c' for k in g[root]))
        if axis == 0:
            v = [-.13,.65*b,0.,0.,0.,1.2]
            u = .6
        else:
            q = .27*benzyl-.17*b
            v = [.25*benzyl-.075*b,0.,.12*b,0.,0.,0.,.18*benzyl]
            u = .044+.013*b+.05*benzyl
    return v,u,q

def _domain(names,axis):
    f = [_features(s,axis) for s in names]
    x = np.array([r[0] for r in f],dtype=float)
    u = np.array([r[1] for r in f],dtype=float)
    q = np.array([r[2] for r in f],dtype=float)
    k = x@x.T+np.diag(u)
    m = k.mean(axis=0)
    k = k-m[:,None]-m[None,:]+m.mean()
    scale = max(float(np.trace(k)/len(names)),1.e-9)
    return (names,x,u,m,scale),k/scale,q

def _cross(domain,s,axis):
    names,x,u,m,scale = domain
    f,_,q = _features(s,axis)
    k = x@np.array(f,dtype=float)
    if s in names:
        j = names.index(s)
        k[j] += u[j]
    return (k-k.mean()-m+m.mean())/scale,q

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
    di,ki,_ = _domain(im,0)
    dt,kt,q = _domain(th,1)
    mu = y.mean(axis=(1,2))
    z = y-mu[:,None,None]
    ai = z.mean(axis=2)
    at = z.mean(axis=1)
    h = z-ai[:,:,None]-at[:,None,:]
    qm = float(q.mean())
    q = q-qm
    slope = float((at.mean(axis=0)@q)/(q@q+.003))
    trend = slope*q
    z = z-trend[None,None,:]
    vh = max(_energy(h),.00015)
    vi = _energy(ai)
    vt = .60*_energy(at)+.40*_energy(at-trend[None,:])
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
    state = (ca,di,dt,mu,alpha,float(a),float(b),float(d),qm,slope)
    return state,int(alpha.size+mu.size+5),0

def predict(state,imine,thiol,catalyst):
    ca,di,dt,mu,alpha,a,b,d,qm,slope = state
    j = ca.index(catalyst)
    x,_ = _cross(di,imine,0)
    t,q = _cross(dt,thiol,1)
    w = alpha[j]
    return float(mu[j]+slope*(q-qm)+a*(x@w.sum(axis=1))+
                 b*(w.sum(axis=0)@t)+d*(x@w@t))
