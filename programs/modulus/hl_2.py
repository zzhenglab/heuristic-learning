import numpy as np

def features(x,r):
    d=x['d']
    v=np.log(x['v'])[:,None]
    t=np.log(d)-v/3
    u=np.log(x['lo']/d)
    w=np.log(x['hi']/d)
    spread=np.log1p(5*x['s']/d)
    shell=np.diff(t,axis=1)
    h=np.hstack((v*1.25,t*1.45,u*.68,w*.68,spread*.28,
                 shell*.68,t[:,0:1]*1.7,t[:,-1:]*1.45))
    a=x['c']
    g=[0,1,18]+[1,2,13,14,15,16,17,18]*2+list(range(1,19))*2
    g+=[1,2]+[3]*15+list(range(4,19))+[1,2]+[3]*15
    p=np.repeat(np.arange(8),[1,2,8,8,18,18,32,17])
    groups=a@np.eye(19)[g]
    periods=a@np.eye(8)[p]
    residual=v-a@r
    bonds=np.array([1,1,2,3,4,5,6,6,6,5,4,2,2,3,4,3,2,1,1])
    density=np.log(groups@bonds[:,None])-v
    level=np.array([0,.08,.18,.24,.32,.38,.43,.46,.49,.51,.52,.49,.39,
                    .42,.55,.69,.84,1.,.8])
    polarity=level[g]-.052*(p-4)
    polarity[1]=.6
    chem=np.column_stack((polarity,r[:,0]*.30,bonds[g]*.13,p*.11))
    means=a@chem
    spread=np.sqrt(np.maximum(a@(chem*chem)-means*means,0)+.0001)
    variance=(a@(polarity[:,None]*r)-means[:,:1]*(a@r))
    h=np.hstack((h,means,spread*1.6,variance*1.45,
                 residual*2.5,density*.82))
    c=np.sqrt(np.hstack((.34*a,.55*groups,.11*periods)))
    return c,h

def kernel(a,b):
    c,h=a
    C,H=b
    g=c@C.T
    z=-2*(h@H.T)
    z+=np.sum(h*h,axis=1)[:,None]
    z+=np.sum(H*H,axis=1)
    z+=1.52*(1-g)
    np.maximum(z,0,out=z)
    np.sqrt(z,out=z)
    z*=1.29
    out=np.exp(-z)
    out*=1+z+z*z/3
    out+=1.1*g
    out+=.6*(h@H.T)
    return out

def gram(a,b):
    out=np.empty((len(a[0]),len(b[0])))
    for i in range(0,len(out),320):
        out[i:i+320]=kernel(tuple(t[i:i+320] for t in a),b)
    return out

def solve(a,y,noise):
    n=len(y)//2
    u=tuple(t[:n] for t in a)
    v=tuple(t[n:] for t in a)
    B=np.empty((n,len(y)-n+1))
    B[:,:-1]=gram(u,v)
    B[:,-1]=y[:n]
    A=gram(u,u)
    A.flat[::n+1]+=noise[:n]
    T=np.linalg.solve(A,B)
    del A
    D=gram(v,v)
    D.flat[::len(D)+1]+=noise[n:]
    D-=B[:,:-1].T@T[:,:-1]
    r=y[n:]-B[:,:-1].T@T[:,-1]
    del B
    q=np.linalg.solve(D,r)
    return np.r_[T[:,-1]-T[:,:-1]@q,q]

def fit(x,y):
    a=x['c']
    v=np.log(x['v'])[:,None]
    r=np.linalg.solve(a.T@a+.35*np.eye(104),a.T@(v-2.8))+2.8
    c,h=features(x,r)
    m=h.mean(0)
    h=h-m
    b=y.mean()
    g=c[:,104:123]
    f=np.hstack((a,c*.5,h,g*h[:,0:1],g*h[:,-2:-1],g*h[:,-1:],
                 h[:,:17]**2,h[:,:17]*h[:,-2:-1]))
    i,j=np.triu_indices(19)
    f=np.hstack((f,g[:,i]*g[:,j]*1.5,a*h[:,0:1],a*h[:,-2:-1],
                 a*h[:,-1:],g*h[:,1:2]*2,g*h[:,16:17]*2))
    f-=f.mean(0)
    pilot=np.linalg.solve(f.T@f+.35*np.eye(f.shape[1]),f.T@(y-b))
    resid=y-b-f@pilot
    noise=.018*(1+(np.abs(resid)/.119)**3)
    del f
    w=solve((c,h),y-b,noise)
    return (w,b,r),(m,c,h)

def predict(x,state):
    (w,b,r),(m,C,H)=state
    c,h=features(x,r)
    h=h-m
    out=np.empty(len(c))
    for i in range(0,len(c),256):
        out[i:i+256]=kernel((c[i:i+256],h[i:i+256]),(C,H))@w+b
    return out
