import numpy as np
import re

def _graph(s):
    a=[]
    g=[]
    stack=[]
    ring={}
    p=-1
    for t in re.findall(r'Cl|Br|\[[^\]]+\]|[A-Za-z]|\d|\(|\)',s):
        if t=='(':
            stack.append(p)
        elif t==')':
            p=stack.pop()
        elif t.isdigit():
            if t in ring:
                j=ring.pop(t)
                g[p].append(j)
                g[j].append(p)
            else:
                ring[t]=p
        else:
            if t.startswith('['):
                t=re.findall(r'Cl|Br|[A-Za-z]',t)[0]
            a.append(t)
            g.append([])
            j=len(a)-1
            if p>=0:
                g[p].append(j)
                g[j].append(p)
            p=j
    return a,g

def _aryl(a,g,root,link):
    d={root:0}
    queue=[root]
    for j in queue:
        for k in g[j]:
            if k not in d and a[k] in ('c','n','o','s','b'):
                d[k]=d[j]+1
                queue.append(k)
    f=float(len(d)>6)
    e=-.14*f
    o=z=h=0.
    for j in d:
        if a[j]=='n':
            e+=.7
            h+=.75
        if a[j] in ('o','s'):
            e-=.46
            h+=.55
        for k in g[j]:
            if k in d or k==link:
                continue
            atom=a[k]
            nb=[a[u] for u in g[k] if u!=j]
            meta=d[j]==2
            bulk=.65
            if atom=='O':
                val=.18 if meta else -.84
                bulk=.75
            elif atom=='N':
                val=1.35 if nb.count('O')>=2 else (-.25 if meta else -1.1)
                bulk=.9
            elif atom=='F':
                val=.56 if meta else .12
                bulk=.25
            elif atom in ('Cl','Br','I'):
                val=.66 if meta else .42
                bulk=.68 if atom=='Cl' else .83
            elif atom=='C':
                if nb.count('F')>=2:
                    val=.85 if meta else 1.
                    bulk=1.
                elif 'O' in nb or 'N' in nb:
                    val=.76
                    bulk=.85
                else:
                    val=-.15 if meta else -.37
                    bulk=.65+.12*len(nb)
            elif atom=='S':
                val=.9 if 'O' in nb else -.25
            else:
                val=.05
            e+=val
            z+=bulk
            if d[j]==1:
                o+=bulk
    if f and any(len(g[k])>=3 for k in g[root] if k in d):
        o+=.92
    return max(-1.4,min(1.5,e)),o,f,z,h

def _features(s,axis):
    a,g=_graph(s)
    root=link=-1
    for j in range(len(a)):
        if axis==0 and a[j]=='N':
            for k in g[j]:
                if a[k]=='C' and len(g[k])==2:
                    for u in g[k]:
                        if u!=j:
                            root,link=u,k
        if axis==1 and a[j]=='S' and len(g[j])==1:
            root,link=g[j][0],j
    arom=root>=0 and a[root] in ('c','n','s','o')
    q=0.
    if arom:
        e,o,f,z,h=_aryl(a,g,root,link)
        if axis==0:
            v=[.14*e,.31*o,.25*f,.13*z,.4*h,0.]
            u=.59+.025*min(z,1.)+.075*f+.11*h
        else:
            q=1.+.072*e-.055*o
            v=[1.+.035*e,.13*e,.29*o,.2*f,.06*z,.23*h,0.]
            u=.043+.012*min(z,1.)+.07*f+.08*h
    else:
        b=benzyl=0.
        if root>=0:
            b=max(0.,len(g[root])-2.)
            benzyl=float(any(a[k]=='c' for k in g[root]))
        if axis==0:
            v=[-.13,.55*b,0.,0.,0.,1.2]
            u=.6
        else:
            q=.27*benzyl-.17*b
            v=[.25*benzyl-.075*b,0.,.12*b,0.,0.,0.,.18*benzyl]
            u=.044+.013*b+.05*benzyl
    return v,u,q,1. if arom else -1.

def _domain(names,axis,mult=1.):
    f=[_features(s,axis) for s in names]
    x=np.array([r[0] for r in f])
    u=np.array([r[1] for r in f])*mult
    q=np.array([r[2] for r in f])
    fam=np.array([r[3] for r in f])
    k=x@x.T+np.diag(u)
    m=k.mean(axis=0)
    k=k-m[:,None]-m[None,:]+m.mean()
    scale=max(float(np.trace(k)/len(names)),1.e-9)
    return (names,x,u,m,scale),k/scale,q,fam

def _cross(domain,s,axis):
    names,x,u,m,scale=domain
    f,_,q,p=_features(s,axis)
    k=x@np.array(f)
    if s in names:
        j=names.index(s)
        k[j]+=u[j]
    return (k-k.mean()-m+m.mean())/scale,q,p

def _energy(x):
    t=max(3.8*float(np.median(np.abs(x))),.045)
    return float(np.mean(np.minimum(x*x,t*t)))

def fit(rows):
    im=sorted(set(r[0] for r in rows))
    th=sorted(set(r[1] for r in rows))
    ca=sorted(set(r[2] for r in rows))
    ni,nt,nc=len(im),len(th),len(ca)
    y=np.empty((nc,ni,nt))
    for i,t,c,v in rows:
        y[ca.index(c),im.index(i),th.index(t)]=v
    di,ki,_,_=_domain(im,0)
    dt,kt,q,fam=_domain(th,1)
    r=y-np.median(y,axis=1,keepdims=True)
    s=np.sqrt(np.mean(r*r,axis=(1,2),keepdims=True))
    lim=1.22*s+1.16*np.median(s)+.018
    y=y-.54*(r-np.clip(r,-lim,lim))
    mu=y.mean(axis=(1,2))
    z=y-mu[:,None,None]
    ai=z.mean(axis=2)
    at=z.mean(axis=1)
    h=z-ai[:,:,None]-at[:,None,:]
    qm=float(q.mean())
    q=q-qm
    gain=(at@q)/(q@q+.003)
    slope=float(gain.mean())
    vh=max(_energy(h),.00015)
    vi=_energy(ai)
    a0=max(vi-vh/(nt-1),.22*vi,.00055)
    d0=.43*vh+.00008
    n0=.59*vh*ni*nt/((ni-1)*(nt-1))+.00018
    diff=fam[:,None]!=fam[None,:]
    same=(~diff)&(~np.eye(nt,dtype=bool))
    v=z-at[:,None,:]
    lv=np.mean(v*v,axis=1)
    cw=1./(.055+np.sqrt(lv.mean(axis=1)))
    cw=cw/cw.sum()
    cov=np.einsum('cit,ciu,c->tu',v,v,cw)/(ni-1)
    own=np.diag(cov)
    pair=(own[:,None]+own[None,:])*.5
    err=pair-cov
    norm=cov/(pair+.0004)*own.mean()
    near=float(norm[same].mean())
    far=float(norm[diff].mean())
    eps=max(float(own.mean()-near),.0003)
    a=.29*a0+.71*max(.00018,.5*(near+far)*(ni-1)/ni)
    d=.29*d0+.71*max(.00015,.5*(near-far)*(ni-1)/ni)
    noise=.29*n0+.71*eps
    p=fam-fam.mean()
    p=p/(p@p)
    bc=(at-slope*q)@p
    between=float(cw@(bc*bc)-(p@cov@p)/ni)
    b=.15*_energy(at)+.85*max(.002,between)
    gaps=at[:,:,None]-at[:,None,:]
    gaps-=np.einsum('c,ctu->tu',cw,gaps)[None,:,:]
    spec=.5*np.einsum('c,ctu->tu',cw,gaps*gaps)/(1.-cw@cw)-err/ni
    kd=np.diag(kt)
    prior=.92*b*((kd[:,None]+kd[None,:])*.5-kt)
    mult=np.empty(nt)
    for j in range(nt):
        mask=same&(fam[:,None]==fam[j])
        if not np.any(mask):
            mask=same
        target=.76*spec[mask].mean()+.24*spec[same].mean()
        ratio=target/max(float(prior[mask].mean()),.0001)
        mult[j]=.18+.82*np.clip((ratio-.11)/.89,.01,2.55)
    dt,kt,_,_=_domain(th,1,mult)
    st=np.clip((mu-mu.mean())/max(float(mu.std()),.12),-2.1,2.1)
    sc=np.array([1. if 'CCCC' in c else -1. for c in ca])
    u=np.outer(st,st)
    v=np.outer(sc,sc)
    gb=b*(.055+.043*u+.024*v+.92*np.eye(nc))
    gi=.034+.034*u+.018*v+.945*np.eye(nc)
    c=.08*u+.035*v
    adj=c@np.linalg.solve(c+np.eye(nc),gain-slope)
    slope=slope+adj-adj.mean()
    k=np.kron(gi,np.kron(ki,a+d*np.outer(fam,fam)))
    k+=np.kron(gb,np.kron(np.ones((ni,ni)),kt))
    rel=np.clip(.91*(own-own.mean())/(own.mean()+.0005),-.52,.78)
    lv=.57*lv+.43*np.mean(h*h,axis=1)
    lm=lv.mean(axis=1,keepdims=True)
    rm=np.clip(rel+(ni-1)/(ni+.8)*(lv-lm)/(lm+.005),-.74,1.42)
    ji=np.ones((ni,ni))/ni
    pt=np.eye(nt)-np.ones((nt,nt))/nt
    reg=np.kron(np.eye(ni)-ji,np.diag(rel))
    k+=noise*np.kron(np.eye(nc),np.eye(ni*nt)+reg)
    n=ni*nt
    for j in range(nc):
        m=j*n
        k[m:m+n,m:m+n]+=noise*np.kron(ji,pt@np.diag(rm[j])@pt)
    rhs=(z-slope[:,None,None]*q).ravel()
    w=np.linalg.solve(k,rhs).reshape(nc,ni,nt)
    mu-=noise*(w.mean(axis=1)*rm).mean(axis=1)+slope*qm
    ia=a*(gi@w.sum(axis=2))
    idf=d*(gi@(w@fam))
    tb=gb@w.sum(axis=1)
    state=(ca,di,th,mult,mu,ia,idf,tb,slope)
    return state,int(ia.size+idf.size+tb.size+2*nc+mult.size),0

def predict(state,imine,thiol,catalyst):
    ca,di,th,mult,mu,ia,idf,tb,slope=state
    dt,_,_,_=_domain(th,1,mult)
    j=ca.index(catalyst)
    x,_,_=_cross(di,imine,0)
    t,q,f=_cross(dt,thiol,1)
    return float(mu[j]+slope[j]*q+x@(ia[j]+f*idf[j])+t@tb[j])
