import numpy as np
from itertools import combinations, product
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import solve

def dot(a,b):
    return np.einsum('...i,...i->...',a,b)

def unit(a):
    r=np.sqrt(dot(a,a)+1.e-24)
    return a/r[...,None],r

def pull(u,r,g):
    return (g-u*dot(g,u)[...,None])/r[...,None]

def add_rows(g,i,v):

    if len(i):
        order=np.argsort(i)
        which,start=np.unique(i[order],return_index=True)
        g[which]+=np.add.reduceat(v[order],start,axis=0)

def topology(z,r):
    i,j=np.triu_indices(len(z),1)
    radii=np.array([{1:.31,6:.76,7:.71,8:.66,9:.57,16:1.05,17:1.02}.get(int(a),.8) for a in z])
    d=r[:,j]-r[:,i]
    mask=np.median(dot(d,d),axis=0)<(1.23*(radii[i]+radii[j]))**2
    return np.array([i[mask],j[mask]],dtype=np.int16)

def labels(z,N):
    color=list(map(int,z))
    for _ in z:
        keys=[(x,tuple(sorted(color[j] for j in N[i]))) for i,x in enumerate(color)]
        ids={v:k for k,v in enumerate(sorted(set(keys)))}
        refined=[ids[k] for k in keys]
        if len(set(color))==len(ids):
            return refined
        color=refined
    return color

def pathkey(color,path):
    a=tuple(color[i] for i in path)
    return min(a,a[::-1])

def centers(raw,keys):
    ids={k:i for i,k in enumerate(sorted(set(keys)))}
    idx=[ids[k] for k in keys]
    sums=np.bincount(idx,raw.mean(axis=1))
    return sums/np.bincount(idx),np.array(idx,dtype=int)

class Graph:
    def __init__(self,z,edges):
        self.z=z=np.asarray(z,dtype=int)
        self.edges=edges
        n=len(z)
        g=np.zeros((n,n),bool)
        g[tuple(edges)]=True
        g|=g.T.copy()
        self.D=shortest_path(g,directed=False,unweighted=True)
        self.N=N=[tuple(np.where(row)[0]) for row in g]
        self.color=labels(z,N)
        self.B=B=[tuple(e) for e in edges.T.tolist()]
        self.A=A=[(i,j,k) for j in range(n) for i,k in combinations(N[j],2)]
        I=[(i,j,k,l) for j in range(n) for i,k,l in combinations(N[j],3) if len(N[j])==3]
        self.I=I
        self.T=T=[(i,j,k,l) for j,k in B for i,l in product(N[j],N[k]) if i!=k and l!=j and i!=l]
        self.P=P=[(i,j) for i,j in combinations(range(n),2) if self.D[i,j]>=3]
        def gather(paths,indices):
            return np.array([[p[i] for p in paths] for i in indices],int)
        self.pairs=gather(B+P,[0,1])

        ray={(i,j):a for a,(i,j) in enumerate(B)}
        ray.update({(j,i):a+len(B) for a,(i,j) in enumerate(B)})
        def rays(paths,indices):
            return np.array([[ray[p[u],p[v]] for p in paths] for u,v in indices],int)
        self.angle=rays(A,[(1,0),(1,2)])
        self.triple=rays(I,[(1,0),(1,2),(1,3)])
        self.torsion=rays(T,[(1,0),(1,2),(2,3)])
        self.alpha=np.array([2.05 if 1 in z[[i,j]] else 1.85 for i,j in B])[:,None]
        rad=np.array([{1:1.20,6:1.70,7:1.55,8:1.52}.get(int(e),1.7) for e in z])
        self.contact=np.array([rad[i]+rad[j] for i,j in P])[:,None]
        self.keys=[pathkey(self.color,p) for p in B+A]
        self.idx=centers(np.zeros((len(B+A),1)),self.keys)[1]
        self.offsets=np.cumsum([1,len(B),len(A),len(I),len(T),len(T),len(P),len(P)])

    def geometry(self,R,ref=None,grad=None):

        i,j=self.pairs
        u,r=unit((R[:,j]-R[:,i]).transpose(1,0,2))
        nb=len(self.B)
        h=np.concatenate((u[:nb],-u[:nb]))
        a,b=self.angle
        co=np.clip(dot(h[a],h[b]),-1.+1.e-14,1.-1.e-14)
        raw=np.vstack((r[:nb],np.arccos(co)))
        if ref is None:
            return centers(raw,self.keys)[0]
        d=raw-ref[self.idx,None]
        x=-np.expm1(-self.alpha*d[:nb])/(.04*self.alpha)
        y=d[nb:]/.10
        f,g,k=self.triple
        w=dot(h[f],np.cross(h[g],h[k]))/.20
        l,m,n=self.torsion
        p,rp=unit(np.cross(h[l],h[m]))
        q,rq=unit(np.cross(h[n],h[m]))
        c=dot(p,q)
        s=dot(np.cross(p,q),h[m])
        delta=r[nb:]-self.contact
        v=10./(1.+9.*np.exp(2.8*np.minimum(delta,50.)))
        t=3./np.sqrt(1.+r[nb:]**2)
        if grad is None:
            return np.vstack((np.ones((1,len(R))),x,y,w,c,s,v,t))

        _,gx,gy,gw,gc,gs,gv,gt=np.split(grad,self.offsets[:-1],axis=0)
        gr=np.vstack((gx*(25.-self.alpha*x),
            -2.8*gv*v*(1.-v/10.)-gt*r[nb:]*t**3/9.))
        gh=np.zeros_like(h)
        ga=(-10.*gy/np.sqrt(1.-co**2))[...,None]
        add_rows(gh,a,ga*h[b])
        add_rows(gh,b,ga*h[a])
        for u1,u2,u3 in ((f,g,k),(g,k,f),(k,f,g)):
            add_rows(gh,u1,(5.*gw)[...,None]*np.cross(h[u2],h[u3]))
        gc,gs=gc[...,None],gs[...,None]
        gp=pull(p,rp,gc*q+gs*np.cross(q,h[m]))
        gq=pull(q,rq,gc*p+gs*np.cross(h[m],p))
        add_rows(gh,l,np.cross(h[m],gp))
        add_rows(gh,n,np.cross(h[m],gq))
        add_rows(gh,m,np.cross(gp,h[l])+np.cross(gq,h[n])+gs*np.cross(p,q))
        gd=u*gr[...,None]
        gd[:nb]+=pull(u[:nb],r[:nb],gh[:nb]-gh[nb:])
        out=np.zeros((len(self.z),len(R),3))
        add_rows(out,j,gd)
        add_rows(out,i,-gd)
        return out.transpose(1,0,2)

VERSION=3
def basis(G,ref):
    o=G.offsets
    z,N,D,h=G.z,G.N,G.D,G.color
    bank={}
    def add(level,key,weight,i,j=0,k=0):
        bank.setdefault((level,str(key)),[]).append((i,j,k,weight))
    def pairkey(a,b):
        return (sorted((pathkey(h,a),pathkey(h,b))),sorted((min(h[i],h[j]),max(h[i],h[j]),D[i,j]) for i in a for j in b))
    stretch=[]
    for i,p in enumerate(G.B+G.A,1):
        name=pathkey(h,p)
        stretch.append((i,p))
        bond=len(p)==2
        add(0,('equilibrium',name),.85,i)
        add(0,('elastic',name),.85 if bond else .58,i,i)
        add(2,('cubic',name),.019 if bond else .028,i,i,i)
    for i,(a,b,c,d) in enumerate(G.I,o[2]):
        add(0,('pyramid',h[b]),.52,i,i)
    planar=[]
    mobile=[]
    for l,p in enumerate(G.T):
        a,b,c,d=p
        i=o[3]+l
        s=o[4]+l
        name=pathkey(h,p)
        if len(N[b])==len(N[c])==3:
            add(0,('pi',name),5.,s,s)
            add(2,('cis',name),1.7,i)
            planar.append((s,p))
        else:
            mobile.append((i,s,p))
            add(1,('rot1',name),1.0,i)
            add(1,('rot2',name),1.0,i,i)

            w=.36 if len(N[b])==len(N[c])==4 else .68
            add(0,('rot3',name),4*w,i,i,i)
            add(0,('rot3',name),-3*w,i)
    for l,p in enumerate(G.P):
        a,b=p
        key=(pathkey(h,p),D[a,b])
        i=o[5]+l
        add(2,('pauli',key),.35 if D[a,b]==3 else .58,i)
        add(3,('tail',key),2.,o[6]+l)
        if VERSION==3:
            add(2,('wall',key),.12,i,i)
            for j,q in stretch:
                if a in q or b in q:
                    add(4,('response',pairkey(p,q)),.045,i,j)
    for (i,p),(j,q) in combinations(stretch,2):
        shared=len(set(p)&set(q))
        r=min(D[a,b] for a in p for b in q)
        if r> (2 if VERSION==2 else 1):
            continue
        key=pairkey(p,q)
        scale=.088 if shared>=2 else .052 if shared else .018 if r==1 else .009
        if len(p)==len(q)==2 and shared:
            scale=.083
        add(1 if shared else 4+r,('mix',key),scale,i,j)
        if VERSION==4 and shared:
            for a,b,u in ((i,j,p),(j,i,q)):
                add(3,('anharmonic',key,pathkey(h,u)),.011,a,a,b)
    for (i,p),(j,q) in combinations(planar,2):
        if (p[1:3]!=q[1:3] and set(p[1:3])&set(q[1:3])) or (VERSION==2 and set(p)&set(q)):
            add(3,('twist',pairkey(p,q)),.48 if set(p[1:3])&set(q[1:3]) else .19,i,j)
    for i,s,p in mobile:
        for j,q in stretch:
            if not set(q)&set(p[1:3]):
                continue
            key=pairkey(p,q)
            add(3,('flux',key),.067,i,j)
            if VERSION in (3,4) and set(q)<=set(p):
                add(3,('flux2',key),.047,i,i,j)
                add(4,('soft',key),.022,i,j,j)
    for (i,s,p),(j,t,q) in combinations(mobile,2):
        if p[1:3]!=q[1:3] and set(p[1:3])&set(q[1:3]):
            key=pairkey(p,q)
            add(3,('rotor',key),.09,i,j)
            add(3,('phase',key),.09,s,t)
    budget=(14500-G.edges.nbytes-G.z.size-ref.nbytes)//4
    rows=[]
    starts=[]
    for key in sorted(bank)[:budget]:
        starts.append(len(rows))
        rows.extend(bank[key])
    i,j,k,w=np.asarray(rows).T
    return i.astype(int),j.astype(int),k.astype(int),w,np.array(starts)

def fit(z,R,E):
    edges=topology(z,R)
    G=Graph(z,edges)
    ref=G.geometry(R)
    i,j,k,w,start=basis(G,ref)
    b=G.geometry(R,ref)
    X=np.add.reduceat((w[:,None]*b[i])*b[j]*b[k],start,axis=0)
    mu=X.mean(1)
    X-=mu[:,None]
    y=E-E.mean()
    reg=.115 if VERSION!=4 else .08
    if len(X)<len(y):
        A=X@X.T
        A.flat[::len(A)+1]+=reg**2
        beta=solve(A,X@y,assume_a='pos')
    else:
        A=X.T@X
        A.flat[::len(A)+1]+=reg**2
        beta=X@solve(A,y,assume_a='pos')
    beta=beta.astype(np.float32)
    return dict(z=z,edges=edges,ref=ref,beta=beta,offset=E.mean()-mu@beta)

def predict(model,R):
    G=Graph(model['z'],model['edges'])
    ref=model['ref']
    i,j,k,w,start=basis(G,ref)
    w=w*np.repeat(model['beta'],np.diff(np.r_[start,len(i)]))
    E=np.empty(len(R))
    F=np.empty_like(R)
    for a in range(0,len(R),128):
        sl=slice(a,a+128)
        b=G.geometry(R[sl],ref)
        E[sl]=model['offset']+w@(b[i]*b[j]*b[k])
        grad=np.zeros_like(b)
        for u,v,t in ((i,j,k),(j,i,k),(k,i,j)):
            add_rows(grad,u,w[:,None]*b[v]*b[t])
        F[sl]=-G.geometry(R[sl],ref,grad)
    return E,F
