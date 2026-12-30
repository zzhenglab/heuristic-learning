import numpy as np
from scipy.linalg import solve
from itertools import combinations

class S:

    def __init__(self,v,g=None):
        self.v=v
        self.g={} if g is None else g
    def __add__(self,b):
        if not isinstance(b,S): return S(self.v+b,self.g)
        g=self.g.copy()
        for i,h in b.g.items(): g[i]=g.get(i,0.)+h
        return S(self.v+b.v,g)
    __radd__=__add__
    def scale(self,v,d):
        return S(v,{i:h*d for i,h in self.g.items()})
    def __mul__(self,b):
        if not isinstance(b,S): return self.scale(self.v*b,b)
        g={i:h*b.v[:,None] for i,h in self.g.items()}
        for i,h in b.g.items(): g[i]=g.get(i,0.)+h*self.v[:,None]
        return S(self.v*b.v,g)
    __rmul__=__mul__
    def __pow__(self,p):
        return self.scale(self.v**p,(p*self.v**(p-1))[:,None])
    def exp(self):
        y=np.exp(self.v)
        return self.scale(y,y[:,None])

def dot(x,y):
    return np.einsum('ij,ij->i',x,y)

def topology(z,R):
    radii={1:.31,6:.76,7:.71,8:.66,9:.57,15:1.07,16:1.05,17:1.02}
    a=np.array([radii.get(int(x),.9) for x in z])
    i,j=np.triu_indices(len(z),1)
    dist=np.median(np.linalg.norm(R[:,i]-R[:,j],axis=2),axis=0)
    mask=dist<1.23*(a[i]+a[j])
    return np.stack((i[mask],j[mask]),1).astype(np.int16)

def graph(z,edges):
    nb=[[] for _ in z]
    for i,j in edges.tolist():
        nb[i].append(j)
        nb[j].append(i)
    def ids(keys):
        tab={x:i for i,x in enumerate(sorted(set(keys)))}
        return [tab[x] for x in keys]
    t=ids([(int(x),len(b)) for x,b in zip(z,nb)])
    c=t
    for _ in z:
        d=ids([(c[i],tuple(sorted(c[j] for j in b))) for i,b in enumerate(nb)])
        if d==c: break
        c=d
    return nb,t,c

def pathkey(t,path):
    a=tuple(t[i] for i in path)
    return min(a,a[::-1])

def pairs(nb):
    return [(i,j) for i,b in enumerate(nb) for j in b if i<j]

def angles(nb):
    return [(i,j,k) for j,b in enumerate(nb) for i,k in combinations(b,2)]

def reference(R,nb,c):
    pool={}
    for p in pairs(nb)+angles(nb):
        if len(p)==2:
            i,j=p
            v=np.linalg.norm(R[:,i]-R[:,j],axis=1)
        else:
            i,j,k=p
            x,y=R[:,i]-R[:,j],R[:,k]-R[:,j]
            v=dot(x,y)/np.sqrt(dot(x,x)*dot(y,y)+1.e-24)
        pool.setdefault(pathkey(c,p),[]).append(v.mean())
    return np.array([np.mean(pool[k]) for k in sorted(pool)],dtype=np.float32)

def terms(R,z,nb,t,c,ref,grad):
    keys=sorted(set(pathkey(c,p) for p in pairs(nb)+angles(nb)))
    mu=dict(zip(keys,ref.astype(float)))
    unit={}
    def distance(i,j):
        v=R[:,i]-R[:,j]
        r=np.sqrt(dot(v,v)+1.e-16)
        u=v/r[:,None]
        unit[i,j]=(u,r)
        unit[j,i]=(-u,r)
        return S(r,{i:u,j:-u} if grad else {})
    def product(*paths):
        us=[unit[p][0] for p in paths]
        w=us[1] if len(us)==2 else np.cross(us[1],us[2])
        v=dot(us[0],w)
        g={}
        if grad:
            for m,(i,j) in enumerate(paths):
                u,r=unit[i,j]
                a=us[1-m] if len(us)==2 else np.cross(us[(m+1)%3],us[(m+2)%3])
                h=(a-u*v[:,None])/r[:,None]
                g[i]=g.get(i,0.)+h
                g[j]=g.get(j,0.)-h
        return S(v,g)
    def emit(name,path,y,sd,detail=.45,orient=False):
        for level,cl,s in [(0,t,sd),(1,c,sd*detail)]:
            if s:
                key=tuple(cl[i] for i in path) if orient else pathkey(cl,path)
                yield (level,name,key),y,s
    b={}
    for i,j in pairs(nb):
        p=(i,j)
        dr=distance(i,j)+(-mu[pathkey(c,p)])
        x=(1+(-1)*(-2.05*dr).exp())*(1/.082)
        b[i,j]=b[j,i]=x
        yield from emit('s1',p,x,.50,.9)
        yield from emit('s2',p,x**2,.65,.28)
        yield from emit('s3',p,x**3,.018,.45)
        yield from emit('s4',p,x**4,.002,.2)
    bend={}
    a={}
    for i,j,k in angles(nb):
        p=i,j,k
        q=product((i,j),(k,j))
        a[p]=a[k,j,i]=q
        h=mu[pathkey(c,p)]
        sc=max(.20,1-h*h)
        x=(q+(-h))*(1/(.085*np.sqrt(sc)))
        bend[p]=bend[k,j,i]=x
        yield from emit('a1',p,x,.4,.85)
        yield from emit('a2',p,x**2,.36,.35)
        yield from emit('a3',p,x**3,.022,.45)
        yield from emit('a4',p,x**4,.003,.15)
        yield from emit('ss',p,b[i,j]*b[j,k],.065,.55)
        for l,r in ((i,k),(k,i)):
            yield from emit('ssa',(l,j,r),b[l,j]**2*x,.009,.4,True)
            yield from emit('saa',(l,j,r),b[l,j]*x**2,.011,.4,True)
            yield from emit('sa',(l,j,r),b[l,j]*x,.07,.5,True)
    for j,ls in enumerate(nb):
        for i,k,l in combinations(ls,3):
            for o,r,s in [(i,k,l),(k,i,l),(l,k,i)]:
                h,g=bend[o,j,r],bend[o,j,s]
                for cl,d in [(t,.042),(c,.019)]:
                    key=(cl[j],cl[o])+tuple(sorted([cl[r],cl[s]]))
                    yield (int(cl is c),'fan',key),h*g,d
        if len(ls)==3:
            w=product(*[(i,j) for i in ls])
            yield from emit('oop',(j,),w**2,11.,.45)
    for j,k in pairs(nb):
        for i in nb[j]:
            if i==k: continue
            for l in nb[k]:
                if l in (i,j): continue
                p=i,j,k,l
                u,v=a[i,j,k],a[j,k,l]
                cp=(product((i,j),(l,k))+u*v)*((1.000001+(-1)*u**2)*(1.000001+(-1)*v**2))**(-.5)
                pi=len(nb[j])==3 and len(nb[k])==3
                if pi:
                    yield from emit('soft',p,b[j,k]*(1+(-1)*cp**2),.43,.4)
                else:
                    for path in (p,p[::-1]):
                        l0,l1,l2,l3=path
                        for label,val in [('bend',bend[l0,l1,l2]),('bond',b[l0,l1])]:
                            yield from emit(label+'stiff',path,val**2*cp,.021,.45,True)
                            yield from emit(label+'barrier',path,val**2*(cp**2),.019,.45,True)
                yield from emit('d1',p,cp,1.3 if pi else .60)
                yield from emit('d2',p,cp**2,3.0 if pi else .53)
                yield from emit('d3',p,4*cp**3+(-3)*cp,.30)
                x,y=bend[i,j,k],bend[j,k,l]
                yield from emit('aa',p,x*y,.032,.5)
                yield from emit('aac',p,x*y*cp,.043,.5)
                for path,h,g in [(p,x,y),(p[::-1],y,x)]:
                    s=b[path[0],path[1]]
                    yield from emit('sac',path,s*g,.021,.5,True)
                    if not pi:
                        for label,vec in [('s',s),('b',b[j,k]),('a',h)]:
                            yield from emit(label+'t',path,vec*cp,.073,.45,True)
                            yield from emit(label+'tt',path,vec*(cp**2),.065,.45,True)
                            yield from emit(label+'ttt',path,vec*(4*cp**3+(-3)*cp),.031,.4,True)
                yield from emit('ssp',p,b[i,j]*b[k,l]*cp,.043,.5)
                yield from emit('ss2',p,b[i,j]*b[k,l],.026,.5)
    for i,j in combinations(range(len(z)),2):
        if j in nb[i] or set(nb[i]).intersection(nb[j]): continue
        r=distance(i,j)
        h=int(z[i]==1)+int(z[j]==1)
        yield from emit('rep',(i,j),(-3.5*(r+(-3.10+.46*h))).exp(),.62,.35)
        yield from emit('el',(i,j),(r**2+.64)**(-.5),10.,.55)

def design(m,R,weights=None):
    z=m['z']
    nb,t,c=graph(z,m['edges'])
    R=np.asarray(R,dtype=float)
    pred=weights is not None
    if pred:
        E=np.full(len(R),m['offset'],dtype=float)
        F=np.zeros_like(R)
    else:
        cols={}
    for k,y,s in terms(R,z,nb,t,c,m['ref'],pred):
        if pred:
            w=weights.get(k,0.)*s
            E+=y.v*w
            for j,g in y.g.items(): F[:,j]-=w*g
        else:
            if k not in cols: cols[k]=np.zeros(len(R))
            cols[k]+=y.v*s
    return (E,F) if pred else cols

def layout(m):
    n=(15872-sum(m[k].nbytes for k in ['z','edges','ref'])-8)//4
    if n<=0: raise ValueError('Graph exceeds byte allowance')
    return n

def fit(z,R,E):
    z=np.array(z,dtype=np.uint8)
    R=np.asarray(R,float)
    E=np.asarray(E,float).reshape(-1)
    e=topology(z,R)
    nb,t,c=graph(z,e)
    m=dict(z=z,edges=e,ref=reference(R,nb,c))
    cols=design(m,R)
    keys=sorted(cols)[:layout(m)]
    X=np.stack([cols[k] for k in keys],axis=1)
    mean=X.mean(0)
    X-=mean
    G=X.T@X
    G.flat[::len(G)+1]+=.20**2
    w=solve(G,X.T@(E-E.mean()),assume_a='pos').astype(np.float32)
    m.update(w=w,offset=np.array(E.mean()-mean@w))
    assert sum(v.nbytes for v in m.values())<=16384
    return m

def predict(m,z,R):
    if not np.array_equal(m['z'],z): raise ValueError('Index mismatch')
    keys=sorted(design(m,R[:1]))[:layout(m)]
    w=dict(zip(keys,m['w'].astype(float)))
    blocks=[design(m,R[i:i+512],w) for i in range(0,len(R),512)]
    return tuple(np.concatenate(v) for v in zip(*blocks))
