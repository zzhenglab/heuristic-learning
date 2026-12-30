import numpy as np

def codes(X):
    l,a,b,h=X.T
    return (l*3+b)*15+h,a

def prior(m):
    z=np.arange(180)
    def match(x):
        return (x[:,None]==x[None,:]).astype(float)
    L=match(z//45)
    B=match((z//15)%3)
    R=match(z%5)
    G=match((z%15)//5)
    H=R*G
    x=np.clip((m+2.)/39.,.10,1.34)*np.clip((128.-m)/62.,.65,1.)
    s=x[:,None]*x[None,:]
    K=(9+70*s)+(9+75*s)*B+(3+15*s)*L+(2+10*s)*H
    K+=s*(15*L*B+10*B*H+4*L*H+8*G+5*R+10*B*G+8*B*R)
    return K,14.+51*x

def fit(X,y):
    k,j=codes(X)
    cnt=np.bincount(k,minlength=180)
    m=np.bincount(k,weights=y,minlength=180)/np.maximum(cnt,1)
    K0,var=prior(m)
    K=K0
    beta=np.zeros(len(y))
    amp=np.ones(22)
    for step in range(13):
        ops=[]
        G=np.eye(180)*1e-8
        h=np.zeros(180)
        for a in range(22):
            ii=np.where(j==a)[0]
            ids=k[ii]
            C=amp[a]*K[ids][:,ids]+np.diag(var[ids]*amp[a]**.35)
            W=np.linalg.inv(C)
            G[np.ix_(ids,ids)]+=W
            h[ids]+=W@y[ii]
            ops.append((ii,ids,W))
        m=np.linalg.solve(G,h)
        F=np.zeros((180,22))
        T=np.zeros((180,180))
        amp_new=np.ones(22)
        for a in range(22):
            ii,ids,W=ops[a]
            r=y[ii]-m[ids]
            w=W@r
            beta[ii]=amp[a]*w
            F[:,a]=K[:,ids]@w*np.sqrt(amp[a])
            T[np.ix_(ids,ids)]+=amp[a]*W
            score=r@w/(.93*len(r))
            amp_new[a]=np.clip(amp[a]*score,.2,4.)
        if step<12:
            C=K+(F@F.T-(21./22.)*K@T@K)/21.
            K=.12*K0+.44*(C+C.T)
            amp=.25+.75*amp_new/np.mean(amp_new)
    return ((m,beta,K),(k,j),len(y))

def predict(state,X):
    m,beta,K=state[0]
    ki,ji=state[1]
    k,j=codes(X)
    z=m[k]
    for a in range(22):
        r=j==a
        t=ji==a
        z[r]+=K[k[r]][:,ki[t]]@beta[t]
    return z
