import numpy as np
from itertools import combinations

def connect(z, R):
    radii = {1:.31, 6:.76, 7:.71, 8:.66, 9:.57, 15:1.07, 16:1.05, 17:1.02}
    a = np.array([radii.get(int(x), .8) for x in z])
    d = np.linalg.norm(R[:, :, None]-R[:, None, :], axis=-1)
    return ((np.median(d,axis=0) < 1.22*(a[:,None]+a)) &
            ~np.eye(len(a),dtype=bool)).astype('u1')

class V:

    def __init__(self, x, *parents):
        self.x, self.parents, self.g = x, parents, 0.
    def __add__(self, b):
        if isinstance(b,V):
            return V(self.x+b.x,(self,1.),(b,1.))
        return V(self.x+b,(self,1.))
    __radd__ = __add__
    def __mul__(self,b):
        if isinstance(b,V):
            return V(self.x*b.x,(self,b.x),(b,self.x))
        return V(self.x*b,(self,b))
    __rmul__ = __mul__
    def __sub__(self,b):
        return self + b*(-1.)
    def __rsub__(self,b):
        return self*(-1.) + b
    def __pow__(self,k):
        return V(self.x**k,(self,k*self.x**(k-1)))
    def exp(self):
        y = np.exp(self.x)
        return V(y,(self,y))
    def acos(self):
        y = np.clip(self.x,-1+1.e-10,1-1.e-10)
        return V(np.arccos(y),(self,-1./np.sqrt(1.-y*y)))

def unique(keys):
    table = {x:i for i,x in enumerate(sorted(set(keys)))}
    return np.array([table[x] for x in keys]), len(table)

def graph(z,A):
    n = len(z)
    nb = [list(np.flatnonzero(row)) for row in A]
    local = [(int(x), len(b)) for x,b in zip(z,nb)]
    c = unique(local)[0]
    for _ in range(5):
        c = unique([(u,tuple(sorted(c[b]))) for u,b in zip(c,nb)])[0]
    dist = np.where(A,1,n+1)
    np.fill_diagonal(dist,0)
    for k in range(n):
        dist = np.minimum(dist,dist[:,k,None]+dist[k,None,:])
    pairs = list(combinations(range(n),2))
    bonds = [(i,j) for i,j in pairs if A[i,j]]
    bends = [(i,j,k) for j in range(n) for i,k in combinations(nb[j],2)]
    paths = [(i,j,k,l) for j,k in bonds for i in nb[j] if i!=k
             for l in nb[k] if l!=j and l!=i]
    stars = [(j,)+tuple(b) for j,b in enumerate(nb) if len(b)==3]
    return nb,local,c,dist,pairs,bonds,bends,paths,stars

def classes(rows, kind, lab, dist):
    def key(row):
        u = tuple(lab[i] for i in row)
        if kind=='star':
            return (u[0],tuple(sorted(u[1:])))
        tail = (min(5,dist[row[0],row[-1]]),) if kind=='path' else ()
        if kind=='direct':
            return u+tail
        return min(u,u[::-1])+tail
    return [key(r) for r in rows]

class Field:
    def __init__(self,z,A,R,model=None):
        self.A = A
        self.B = len(R)
        self.R = R
        self.train = model is None
        self.blocks,self.centers,self.roots,self.leaves = [],[],[],[]
        self.start = self.pos = 0
        if not self.train:
            self.w,self.mid = model
            self.E = np.full(len(R),self.w[0])

        self.limit = (16384-A.nbytes-8)//8
        self.nb,self.local,self.c,self.dist,pairs,bonds,bends,paths,stars = graph(z,A)
        self.D = ((R[:,:,None]-R[:,None,:])**2).sum(axis=3)
        self.ref = {}
        self.bonds(bonds)
        self.bends(bends)
        if stars:
            self.stars(stars)
        self.nonbond([r for r in pairs if self.dist[r]>=3],z)
        if paths:
            self.torsions(paths)
        self.couplings(bends,paths)
        if paths:
            self.rotor(paths+[r[::-1] for r in paths])
            longer=[(i,j,k,l,m) for i,j,k,l in paths+[r[::-1] for r in paths]
                    for m in self.nb[l] if m not in (i,j,k)]
            if longer:
                self.group(longer,'direct')
                x=self.stretch(0,1)
                y=self.bend(0,1,2)
                a=self.stretch(3,4)
                b=self.bend(2,3,4)
                for t in [x*a,x*b,y*b]:
                    self.term(t,.011,.017,'extended coupling')

    def group(self,rows,kind='path'):
        self.rows = rows
        self.idx,self.m = unique(classes(rows,kind,self.c,self.dist))
        self.pool = unique(classes(rows,kind,self.local,self.dist))[0]
        self.cache = {}
        self.I = np.array(rows).T
    def d2(self,i,j):
        key = tuple(sorted((i,j)))
        if key not in self.cache:
            a,b = self.I[i],self.I[j]
            v = V(self.D[:,a,b])
            self.cache[key] = v
            if not self.train:
                self.leaves.append((v,a,b))
        return self.cache[key]
    def r(self,i,j):
        return self.d2(i,j)**.5
    def cos(self,i,j,k):
        a,b = self.d2(i,j),self.d2(j,k)
        return (a+b-self.d2(i,k))*(a*b)**(-.5)*.5
    def center(self,t):
        if self.train:
            u=np.bincount(self.idx,weights=t.x.mean(axis=0))/np.bincount(self.idx)
            self.centers.extend(u)
        else:
            u=self.mid[self.pos:self.pos+self.m]
        self.pos += self.m
        for r,v in zip(self.rows,u[self.idx]):
            self.ref[r]=self.ref[r[::-1]]=v
    def rel(self,t,*ii):
        return t-np.array([self.ref[tuple(row[i] for i in ii)] for row in self.rows])
    def stretch(self,i,j):
        s=self.rel(self.r(i,j),i,j)
        return (1.-(s*(-1.85)).exp())*(25./1.85)
    def bend(self,i,j,k):
        return self.rel(self.cos(i,j,k).acos(),i,j,k)*11.
    def term(self,t,s,h=0.,name=''):

        if self.start+self.pos+self.m>self.limit:
            return
        if self.train:
            X=np.zeros((self.m,self.B))
            np.add.at(X,self.idx,t.x.T)
            pool=np.zeros(self.m,int)
            pool[self.idx]=self.pool
            self.blocks.append((X.T,s,h,pool,name))
        else:
            w=self.w[self.start+1:self.start+1+self.m][self.idx]
            self.E += t.x @ w
            t.g=t.g+w[None,:]
            self.roots.append(t)
        self.start += self.m
    def bonds(self,rows):
        self.group(rows)
        self.center(self.r(0,1))
        x=self.stretch(0,1)
        self.term(x,.35,.25,'stretch')
        self.term(x*x,.14,.57)
        self.term(x**3,.012,.018)
        self.term(x**4,.001,.002)
    def bends(self,rows):
        if not rows:
            return
        self.group(rows)
        self.center(self.cos(0,1,2).acos())
        y=self.bend(0,1,2)
        self.term(y,.30,.25,'angle')
        self.term(y*y,.16,.42)
        self.term(y**3,.016,.035)
        self.term(y**4,.002,.004)
    def stars(self,rows):
        self.group(rows,'star')
        a,b,c = [self.cos(i,0,j) for i,j in [(1,2),(2,3),(3,1)]]
        q=1.+2.*a*b*c-a*a-b*b-c*c
        self.term(q,4.,10.,'pyramid')
        self.term(q*q,.6,1.)
    def nonbond(self,rows,z):
        if not rows:
            return
        self.group(rows)
        d=self.r(0,1)
        v=np.array([{1:1.2,6:1.7,7:1.55,8:1.52}.get(int(i),1.65) for i in z])
        contact=v[self.I[0]]+v[self.I[1]]
        self.term(((d*(-1.)+contact)*3.4).exp(),.11,.36,'repulsion')
        self.term((d**-1)*3.,.9,2.)
    def torsions(self,rows):
        self.group(rows)
        a,b=self.cos(0,1,2),self.cos(1,2,3)
        g=(self.d2(0,2)+self.d2(1,3)-self.d2(0,3)-self.d2(1,2))
        u=g*.5*(self.d2(0,1)*self.d2(2,3))**(-.5)+a*b
        t=u*((1.-a*a)*(1.-b*b)+1.e-14)**(-.5)
        flat=np.array([len(self.nb[j])==3 and len(self.nb[k])==3
                       for i,j,k,l in rows],float)
        self.term(t,.45,.52,'torsion')
        self.term((2.*t*t-1.)*(1.+9.*flat),.16,.27)
        self.term((4.*t*t-3.)*t,.08,.18)
    def rotor(self,rows):
        self.group(rows,'direct')
        a,b=self.cos(0,1,2),self.cos(1,2,3)
        g=self.d2(0,2)+self.d2(1,3)-self.d2(0,3)-self.d2(1,2)
        u=g*.5*(self.d2(0,1)*self.d2(2,3))**(-.5)+a*b
        t=u*((1.-a*a)*(1.-b*b)+1.e-14)**(-.5)
        x=self.stretch(0,1)
        y=self.bend(0,1,2)
        z=self.stretch(1,2)
        for p,w in [(t,.10),(2.*t*t-1.,.066),((4.*t*t-3.)*t,.032)]:
            self.term(x*p,w,w,'stretch torsion')
            self.term(y*p,w,w)
            self.term(z*p,w*.45,w*.45)
        r=self.stretch(2,3)
        q=self.bend(1,2,3)
        for v in [x*r,y*q,x*q,x*y,x*x,y*y,z*y]:
            self.term(v*t,.015,.024,'rotational stiffness')
    def couplings(self,bends,paths):
        if bends:
            self.group(bends)
            self.term(self.stretch(0,1)*self.stretch(1,2),.048,.09,'stretch pair')
            self.group(bends+[r[::-1] for r in bends],'direct')
            x=self.stretch(0,1)
            y=self.bend(0,1,2)
            self.term(x*y,.046,.08,'stretch bend')
            self.term(x*y*y,.006,.010)
            self.term(x*x*y,.006,.010)
        if paths:
            self.group(paths)
            x=self.stretch(0,1)
            y=self.bend(0,1,2)
            self.term(x*self.stretch(2,3),.024,.046,'remote stretch')
            self.term(y*self.bend(1,2,3),.03,.06,'remote bend')
            self.group(paths+[r[::-1] for r in paths],'direct')
            self.term(self.stretch(0,1)*self.bend(1,2,3),.024,.035)
    def forces(self):
        seen,order=set(),[]
        def visit(t):
            if t in seen:
                return
            seen.add(t)
            for p,a in t.parents:
                visit(p)
            order.append(t)
        for t in self.roots:
            visit(t)
        for t in reversed(order):
            for p,a in t.parents:
                p.g = p.g+t.g*a
        F=np.zeros_like(self.R)
        for v,i,j in self.leaves:
            if not isinstance(v.g,np.ndarray):
                continue
            q=(2.*v.g[:,:,None]*(self.R[:,j]-self.R[:,i])).transpose(1,0,2)
            np.add.at(F.transpose(1,0,2),i,q)
            np.add.at(F.transpose(1,0,2),j,-q)
        return F

def fit(z,R,E):
    A=connect(z,R)
    f=Field(z,A,R)
    X=np.hstack([b[0] for b in f.blocks])
    avg=X.mean(0)
    X-=avg

    W=np.empty_like(X)
    off=0
    for block,s,h,pool,name in f.blocks:
        k=len(pool)
        C=(s*s)*np.eye(k)+(h*h)*(pool[:,None]==pool)
        W[:,off:off+k]=X[:,off:off+k]@C
        off+=k
    K=W@X.T
    K.flat[::len(E)+1] += .075**2
    w=W.T@np.linalg.solve(K,E-E.mean())
    weights=np.r_[E.mean()-avg@w,w]
    return dict(A=A,mid=np.array(f.centers),w=weights)

def predict(z,R,A,mid,w):
    energies,forces=[],[]
    for i in range(0,len(R),64):
        f=Field(z,A,R[i:i+64],(w,mid))
        energies.append(f.E)
        forces.append(f.forces())
    return np.concatenate(energies),np.concatenate(forces)
