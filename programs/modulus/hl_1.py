import numpy as np

def atom_map(x):
    c=x['c']
    d=np.log(x['d'])
    v=np.log(x['v'])[:,None]
    target=np.column_stack([v,d[:,0],d[:,3],d[:,7],d[:,11],d[:,15]])
    center=np.mean(target,axis=0)
    return np.linalg.solve(c.T@c+0.6*np.eye(104),c.T@(target-center))+center

def features(x,z):
    c=x['c']
    v=np.log(x['v'])[:,None]
    d=x['d']
    h=np.log(d)
    g=np.r_[0,1,18,1,2,13:19,1,2,13:19,1:19,1:19,1,2,np.full(15,3),4:19,1,2,np.full(15,3)]
    r=np.searchsorted([2,10,18,36,54,86,103],np.arange(104))+1
    e=np.where(g>=13,g-10,g)
    b=np.where(g>=13, np.minimum(e,8-e), np.minimum(e,12-e))
    pol=1+0.13*g+0.22*(4-r)+0.09*np.maximum(0,g-14)-0.22*((g>8)&(g<13))
    a=np.column_stack([r,g,e,b,pol,g>=13,(g>2)&(g<=12),z])
    m=c@a
    t=np.sqrt(np.maximum(0,c@(a*a)-m*m))
    dv=np.column_stack([v,h[:,0],h[:,3],h[:,7],h[:,11],h[:,15]])-m[:,-6:]
    rho=np.log(m[:,3:4]+0.5)-v
    p=np.exp(6*(v/3-h))
    gaps=np.diff(h,axis=1)
    low=np.log(x['lo']/d)
    high=np.log(x['hi']/d)
    chem=np.column_stack([g,pol,b,z[:,0],z[:,1],r])
    small=np.min(np.where(c[:,:,None]>0,chem[None,:,:],100.),axis=1)
    large=np.max(np.where(c[:,:,None]>0,chem[None,:,:],-100.),axis=1)
    pack=np.column_stack([np.max(gaps,axis=1),np.max(gaps[:,3:],axis=1),np.mean(gaps[:,:4],axis=1),np.log(np.mean(p*p,axis=1)),np.log(np.mean(1/p,axis=1))])
    return np.column_stack([c,v,h,h-v/3,np.arcsinh(20*x['s']/d),np.arcsinh(8*(x['hi']-x['lo'])/d),m,t,dv,rho,np.log(np.mean(p,axis=1)),gaps,low,high,small,large,pack])

def scale_array(a):
    scale=np.repeat([0.55,0.52,0.085,0.078,0.042,0.034,0.075,0.056,0.08,0.18,0.11,0.017,0.026,0.032,0.063,0.063,0.079],[104,1,16,16,16,16,13,13,6,1,1,15,16,16,6,6,5])
    scale[104:]/=np.maximum(np.std(a[:,104:],axis=0),0.01)
    return scale

def kernel(a,b):
    dot=a@b.T
    q=np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*dot
    u=np.sqrt(np.maximum(q,0))
    return (1+u)*np.exp(-u)+0.25*dot+0.15

def apply_l(l,y):
    n=len(y)
    w=y.copy()
    for i in range(0,n,256):
        j=min(n,i+256)
        w[i:j]=l[i:j,i:j]@w[i:j]
        w[j:]-=l[j:,i:j]@w[i:j]
    for i in reversed(range(0,n,256)):
        j=min(n,i+256)
        w[i:j]=l[i:j,i:j].T@(w[i:j]-l[j:,i:j].T@w[j:])
    return w

def solve(f,y):
    n=len(y)
    l=np.empty((n,n))
    noise=0.056
    for i in range(0,n,256):
        j=min(n,i+256)
        k=kernel(f[i:],f[i:j])
        if i:
            k-=l[i:,:i]@l[i:j,:i].T
        u=np.linalg.cholesky(k[:j-i]+noise*np.eye(j-i))
        inv=np.linalg.solve(u,np.eye(j-i))
        l[i:j,i:j]=inv
        l[j:,i:j]=k[j-i:]@inv.T
    w=apply_l(l,y)
    res=noise*w
    adjusted=y-1.23*(res-0.032*np.tanh(res/0.032))
    return apply_l(l,adjusted)

def fit(x,y):
    z=atom_map(x)
    a=features(x,z)
    mu=np.mean(a,axis=0)
    scale=scale_array(a)
    f=(a-mu)*scale
    bias=np.mean(y)
    w=solve(f,y-bias)
    return (w,bias,z),(mu,scale,f)

def predict(x,state):
    (w,bias,z),(mu,scale,f)=state
    a=(features(x,z)-mu)*scale
    out=np.empty(len(a))
    for i in range(0,len(a),256):
        out[i:i+256]=kernel(a[i:i+256],f)@w+bias
    return out
