from itertools import combinations, product
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import solve

def graph(z, R):
    radii = np.array([{1:.32,6:.76,7:.71,8:.66,9:.57,16:1.05}.get(int(v),.79) for v in z])
    i,j = np.triu_indices(len(z),1)
    r = np.median(np.linalg.norm(R[:,i]-R[:,j],axis=-1),axis=0)
    return np.array([i,j],dtype=np.int16).T[r < 1.22*(radii[i]+radii[j])]

def dot(a,b):
    return np.sum(a*b,axis=-1)

def vec(R, i, j):
    v = R[:,i]-R[:,j]
    r = np.sqrt(dot(v,v)+1e-24)
    return v/r[...,None],r

def unitgrad(x,u,r):
    return (x-u*dot(u,x)[...,None])/r[...,None]

class Field:
    def __init__(self, z, edges):
        n = len(z)
        self.z = list(map(int,z))
        adj = np.zeros((n,n),bool)
        for i,j in edges:
            adj[i,j]=adj[j,i]=1
        self.nb = nb = [list(map(int,np.where(row)[0])) for row in adj]
        self.d = np.minimum(99,shortest_path(adj,directed=False)).astype(int)
        col = self.z
        for _ in range(n):
            keys = [(col[i],tuple(sorted(col[j] for j in row))) for i,row in enumerate(nb)]
            mp = {k:i for i,k in enumerate(sorted(set(keys)))}
            new = list(map(mp.get,keys))
            if new == col:
                break
            col = new
        self.col = col
        self.b = b = [tuple(map(int,row)) for row in edges]
        self.a = [(i,j,k) for j,row in enumerate(nb) for i,k in combinations(row,2)]
        self.t = [(i,j,k,l) for j,k in b for i in nb[j] if i!=k
                  for l in nb[k] if l!=j and i!=l]
        self.u = [(i,j) for i,j in combinations(range(n),2) if self.d[i,j]>=3]
        self.ba = b+self.a
        self.base = [self.key(p) for p in self.ba]

    def key(self,p):
        c = tuple(self.col[i] for i in p)
        return min(c,c[::-1])+(int(self.d[p[0],p[-1]]),)

    def relation(self,p,q):
        return min(tuple(self.d[i,j] for i in a for j in b)
                   for a in (p,p[::-1]) for b in (q,q[::-1]))

    def coords(self,R,grad=False):
        vals,blocks = [],[]
        def add(paths,x,*dv):
            vals.append(x)
            if grad:
                blocks.append((np.asarray(paths).T,dv))
        if self.b:
            i,j=np.array(self.b).T
            u,r=vec(R,i,j)
            add(self.b,r,u,-u)
        if self.a:
            i,j,k=np.array(self.a).T
            x,s=vec(R,i,j)
            y,t=vec(R,k,j)
            c=np.clip(dot(x,y),-1+1e-13,1-1e-13)
            dv=()
            if grad:
                d=-1/np.sqrt(1-c*c)
                gx=unitgrad(y,x,s)*d[...,None]
                gy=unitgrad(x,y,t)*d[...,None]
                dv=(gx,-gx-gy,gy)
            add(self.a,np.arccos(c),*dv)
        if self.t:
            i,j,k,l=np.array(self.t).T
            x,r=vec(R,i,j)
            y,s=vec(R,k,j)
            w,t=vec(R,l,k)
            p,q=dot(x,y),dot(w,y)
            X=x-p[...,None]*y
            W=w-q[...,None]*y
            h=1/np.sqrt((dot(X,X)+1e-20)*(dot(W,W)+1e-20))
            c=dot(X,W)*h
            sn=dot(np.cross(x,w),y)*h
            def dphi(factor):
                if not grad:
                    return ()
                gx=-np.cross(y,x)*((factor/r)/(dot(X,X)+1e-20))[...,None]
                gw=np.cross(y,w)*((factor/t)/(dot(W,W)+1e-20))[...,None]
                gy=-(gx*(p*r/s)[...,None]+gw*(q*t/s)[...,None])
                return gx,-gx-gy,gy-gw,gw
            add(self.t,c,*dphi(-sn))
            add(self.t,sn,*dphi(c))
        if self.u:
            i,j=np.array(self.u).T
            u,r=vec(R,i,j)
            add(self.u,r,u,-u)
        return np.column_stack(vals),blocks

    def reference(self,R):
        m=np.concatenate([self.coords(r)[0] for r in np.array_split(R,1+len(R)//256)]).mean(0)
        g=len(self.ba)
        centers=np.array([np.mean([m[i] for i,l in enumerate(self.base) if k==l])
                          for k in self.base],np.float32)
        c=m[g:g+len(self.t)]
        rigid=np.where(abs(c)>.86,np.sign(c),0).astype(np.int8)
        return centers,rigid

    def build(self,centers,rigid):
        self.centers=centers.astype(float)
        self.rigid=rigid
        g=len(self.ba)
        t=len(self.t)
        self.off=off=g+2*t
        u=len(self.u)
        vd={1:1.18,6:1.75,7:1.57,8:1.53}
        self.vdw=np.array([vd.get(self.z[i],1.7)+vd.get(self.z[j],1.7) for i,j in self.u])
        self.morse=np.array([2.12 if 1 in (self.z[i],self.z[j]) else 1.82 for i,j in self.b])
        terms={}
        def term(order,key,scale,*indices):
            terms.setdefault((order,key),[]).append((scale,indices))
        local=self.ba
        tags=self.base
        B=len(self.b)
        for a,k in enumerate(tags):
            s=a<B
            for j,width in enumerate(([28,500,320,2200] if s else [6,70,35,45]),1):
                term(0,('v',k,j),width,*([a]*j))
            for b in range(a):
                p,q=local[a],local[b]
                dist=min(self.d[i,j] for i in p for j in q)
                if dist>3:
                    continue
                if tags[a] < tags[b]:
                    p,q=q,p
                rel=self.relation(p,q)
                if tags[a]==tags[b]:
                    rel=min(rel,self.relation(q,p))
                label=tuple(sorted([tags[a],tags[b]]))+(rel,)
                w=([90,24,7,3] if s else [55,13,4,2] if b<B else [22,6,1.6,.7])[dist]
                term(1+dist*2,('cross',label),w,a,b)
                if dist==0 and len(set(p+q))<=3:
                    for h in (a,b):
                        term(4,('cubic',label,tags[h]),w*(1.45 if h<B else .45),a,b,h)
        for i,p in enumerate(self.u):
            k=self.key(p)
            sep=self.d[p[0],p[1]]
            term(1,('contact',k),.5 if sep==3 else .29,off+i)
            term(3,('wall',k),.08,off+i,off+i)
            term(3,('disp',k),.12,off+u+i,off+u+i,off+u+i,off+u+i,off+u+i,off+u+i)
            term(2,('long',k),2.,off+u+i)
        for i,p in enumerate(self.t):
            k=self.key(p)+(int(rigid[i]),)
            if rigid[i]:
                h=g+t+i
                term(0,('twist',k),12.,h,h)
                term(3,('twist4',k),2.,h,h,h,h)
                for j in range(i):
                    if not rigid[j]:
                        continue
                    q=self.t[j]
                    d=min(self.d[a,b] for a in p[1:3] for b in q[1:3])
                    if d>1:
                        continue
                    l=self.key(q)+(int(rigid[j]),)
                    rel=self.relation(p,q) if k<l else self.relation(q,p)
                    if k==l:
                        rel=min(rel,self.relation(p,q))
                    term(1+3*d,('bend',min(k,l),max(k,l),rel),3. if d==0 else .7,h,g+t+j)
                for j,q in enumerate(local):
                    if set(q).issubset(p):
                        term(4,('oop',k,tags[j],self.relation(p,q)),9 if j<B else 3,h,h,j)
            else:
                harmonics=[g+i]+[off+2*u+j*t+i for j in range(5)]
                for m,(h,w) in enumerate(zip(harmonics,[2.,1.,.65,.18,.07,.055]),1):
                    term(0,('rot',k,m),w,h)
                    if m<=3:
                        for j,q in enumerate(local):
                            if set(p[1:3]).intersection(q):
                                rel=self.relation(p,q)
                                term(2 if m==1 else 4,('rotv',k,m,tags[j],rel),
                                     (2.5 if j<B else .82)/m,h,j)
        for i,p in enumerate(self.t):
            if rigid[i]: continue
            for j,q in enumerate(self.t[:i]):
                if rigid[j] or len(set(p[1:3]) & set(q[1:3]))!=1: continue
                k,l=self.key(p),self.key(q)
                label=min((k,l,self.relation(p,q)),(l,k,self.relation(q,p)))
                term(2,('cs',label),.65,g+i,g+j)
                term(2,('ss',label),.65,g+t+i,g+t+j)
                for a,b in ((i,j),(j,i)):
                    pair=(self.key(self.t[a]),self.key(self.t[b]),self.relation(self.t[a],self.t[b]))
                    term(3,('cc2',pair),.22,off+2*u+a,g+b)
                    term(3,('ss2',pair),.44,g+t+a,g+a,g+t+b)
        budget=(16384-2*2*B-centers.nbytes-rigid.nbytes-8)//4
        self.names=sorted(terms)[:budget]
        self.n=len(self.names)
        self.ops=[]
        for d in (1,2,3,4,6):
            items=[(a,w,ids) for a,k in enumerate(self.names) for w,ids in terms[k] if len(ids)==d]
            if items:
                ids,w,idx=zip(*items)
                L=len(ids)
                M=csr_matrix((w,(ids,np.arange(L))),shape=(self.n,L))
                self.ops.append((np.asarray(idx).T,M))

    def primitive(self,X):
        g=len(self.ba)
        b=len(self.b)
        t=len(self.t)
        P=X[:,:g]-self.centers
        e=np.exp(-self.morse*P[:,:b])
        P[:,:b]=(1-e)/self.morse
        r=X[:,self.off:]
        rep=np.exp(-2.55*(r-self.vdw))
        inv=3./r
        c=X[:,g:g+t]
        terms=[np.ones_like(c),c]
        deriv=[np.zeros_like(c),np.ones_like(c)]
        for j in range(2,7):
            terms.append(2*c*terms[-1]-terms[-2])
            deriv.append(2*terms[-2]+2*c*deriv[-1]-deriv[-2])
        V=np.column_stack([P,X[:,g:self.off],rep,inv]+terms[2:])
        def pull(A):
            Y=A[:,:self.off].copy()
            Y[:,:b]*=e
            for j in range(5):
                h=self.off+2*len(self.u)+t*j
                Y[:,g:g+t]+=A[:,h:h+t]*deriv[j+2]
            a=self.off
            h=a+len(self.u)
            return np.column_stack([Y,-2.55*rep*A[:,a:h]-inv/r*A[:,h:h+len(self.u)]])
        return V,pull

    def calc(self,R,w=None):
        X,blocks=self.coords(R,w is not None)
        P,pull=self.primitive(X)
        out=np.zeros((self.n,len(R)))
        if w is not None:
            A=np.zeros_like(P.T,order='C')
        for ids,M in self.ops:
            v=P.T[ids[0]].copy()
            for col in ids[1:]:
                v*=P.T[col]
            out+=M@v
            if w is not None:
                a=M.T@w
                for j,k in enumerate(ids):
                    m=np.broadcast_to(a[:,None],v.shape).copy()
                    for h,col in enumerate(ids):
                        if h!=j:
                            m*=P.T[col]
                    np.add.at(A,k,m)
        if w is None:
            return out.T
        J=pull(A.T)
        F=np.zeros((R.shape[1],len(R),3))
        start=0
        for ids,parts in blocks:
            end=start+ids.shape[1]
            for col,dv in zip(ids,parts):
                np.add.at(F,col,(-dv*J[:,start:end,None]).transpose(1,0,2))
            start=end
        return w@out,F.transpose(1,0,2)

def train(z,R,E):
    edges=graph(z,R)
    f=Field(z,edges)
    ref,t=f.reference(R)
    f.build(ref,t)
    X=np.vstack([f.calc(r) for r in np.array_split(R,1+len(R)//192)])
    xm=X.mean(0)
    X-=xm
    K=X@X.T
    K.flat[::len(E)+1]+=.055**2
    w=(X.T@solve(K,E-E.mean(),assume_a='pos')).astype(np.float32)
    return dict(edges=edges,ref=ref,t=t,w=w,bias=np.float64(E.mean()-xm@w))

def predict(z,R,m):
    f=Field(z,m['edges'])
    f.build(m['ref'],m['t'])
    parts=[f.calc(r,m['w'].astype(float)) for r in np.array_split(R,1+len(R)//192)]
    E,F=map(np.concatenate,zip(*parts))
    return dict(E=E+m['bias'],F=F)
