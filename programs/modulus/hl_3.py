import numpy as np

def chem(c,r):
    z=np.arange(1,104)
    per=np.searchsorted([2,10,18,36,54,86,118],z)
    g=z-np.array([0,2,10,18,36,54,86])[per]
    g=np.where((per>=5)&(g>=3),np.maximum(3,g-14),g)
    g=np.where((per<3)&(g>=3),g+10,g)
    val=np.where(g>=13,g-10,np.minimum(g,14-g))
    bond=np.where(g>=13,18-g,np.minimum(g,14-g))
    ionic=(g>=15)*.65+(g==14)*.3-(g<3)*.25
    chi=np.where(g>=13,1.18+.34*(g-12)*(2./(per+1))**.54,
                 .9+.115*np.minimum(g,10)-.062*(per-2))
    chi=np.where(z==1,2.2,chi)
    p=np.column_stack([per*.19,g*.045,val*.12,bond*.15,ionic*.77,chi*.42,r*.79])
    mu=c@p
    sig=np.sqrt(np.maximum(0,c@(p*p)-mu*mu))
    low=np.column_stack([np.min(np.where(c>0,v,5.),1) for v in p.T])
    high=np.column_stack([np.max(np.where(c>0,v,-5.),1) for v in p.T])
    return np.hstack([mu,sig,low*.41,high*.41])

def features(x,r):
    c=x['c'][:,1:]
    lv=np.log(x['v'][:,None]/18.0)
    d=x['d']
    u=np.log(d/3.)-lv/3.
    s=x['s']/d
    l=np.log(d/x['lo'])
    h=np.log(x['hi']/d)
    p=chem(c,r)
    g=np.hstack([lv*1.78,u*1.46,s*1.24,l*.50,h*.50,
                 lv-c@r[:,:1],np.log(d[:,:1]/2.5)*2.-c@r[:,1:]])
    b=np.hstack([lv*0+1,c,p,g])
    z=np.hstack([c**.71*.375,p,g])
    return b,z

def kernel(a,b):
    r=a@b.T
    r*=-2
    r+=np.sum(a*a,1)[:,None]
    r+=np.sum(b*b,1)
    np.maximum(r,0,out=r)
    np.sqrt(r,out=r)
    r*=2.14
    return (1+r+r*r/3.)*np.exp(-r)

def lower(z,noise):
    n=len(z)
    f=[]
    z=z.astype(np.float32)
    for i in range(0,n,640):
        j=min(i+640,n)
        m=j-i
        k=kernel(z[i:],z[i:j])
        for _,l in f:
            a=l[-(n-i):]
            k-=a@a[:m].T
        k[:m].flat[::m+1]+=noise
        q=np.linalg.inv(np.linalg.cholesky(k[:m]))
        f.append((q,k[m:]@q.T))
    return f

def forward(f,x):
    a=x.astype(np.float32)
    i=0
    for q,l in f:
        j=i+len(q)
        a[i:j]=q@a[i:j]
        a[j:]-=l@a[i:j]
        i=j
    return a

def back(f,x):
    a=x.copy()
    j=len(a)
    for q,l in reversed(f):
        i=j-len(q)
        a[i:j]=q.T@(a[i:j]-l.T@a[j:])
        j=i
    return a.astype(float)

def robust(z,t):
    f=lower(z,.041)
    u=forward(f,t)
    a=back(f,u)
    m=np.argsort(abs(a))[-530:]
    m=m[abs(a[m])>.45]
    if len(m):
        x=np.zeros((len(a),len(m)),np.float32)
        x[m,np.arange(len(m))]=1
        e=forward(f,x)
        d=.094*(abs(a[m])/.45-1)
        w=np.linalg.solve(e.T@e+np.diag(1/d),a[m])
        a=back(f,u-e@w.astype(np.float32))
    return a

def fit(x,y):
    c=x['c'][:,1:]
    prop=np.column_stack([np.log(x['v']/18),2*np.log(x['d'][:,0]/2.5)])
    r=np.linalg.solve(c.T@c+.6*np.eye(103),c.T@prop)
    b,z=features(x,r)
    w=np.linalg.solve(b.T@b+.14*np.eye(b.shape[1]),b.T@y)
    a=robust(z,y-b@w)
    return (w,a,r),(z,)

def predict(x,state):
    (w,a,r),(cen,)=state
    b,z=features(x,r)
    out=b@w
    for i in range(0,len(out),256):
        out[i:i+256]+=kernel(z[i:i+256],cen)@a
    return out
