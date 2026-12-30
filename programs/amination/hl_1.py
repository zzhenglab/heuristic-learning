import numpy as np

def initial(X,y):
    l,a,b,h = X.T
    j = (l*3+b)*15+h
    k = a*3+b
    ac = np.zeros(66)
    for i in range(9):
        m = np.bincount(j,y-ac[k],minlength=180)/np.maximum(np.bincount(j,minlength=180),1)
        ac = np.bincount(k,y-m[j],minlength=66)/(np.bincount(k,minlength=66)+0.5)
    z = ac.reshape(22,3)
    return ac, np.sqrt(np.mean(z*z,axis=0)+0.0025)

def groups(X):
    l,a,b,h = X.T
    x,s = h//5,h%5
    j = (l*3+b)*15+h
    ab = a*3+b
    c = np.array([1,1,0,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,1,1,0,0])[a] - 0.41
    g = [(h,15,0.1), (l,4,0.18), (b,3,0.18),
        (l*15+h,60,0.15), (b*15+h,45,0.15), (l*3+b,12,0.25), (j,180,0.24),
        (a*4+l,88,1.0), (a*5+s,110,1.8), (a*3+x,66,3.0), (a*15+h,330,2.0),
        (ab*4+l,264,3.5), (ab*5+s,330,4.5), (ab*3+x,198,5.0),
        (ab*15+h,990,6.0), ((a*4+l)*15+h,1320,8.0)]
    w = np.ones(len(X))
    fixed = [(k,n,p,w) for k,n,p in g]
    chem = [
        (l*3+b,12,0.52,c), (b*15+h,45,0.5,c), (l*15+h,60,1.7,c), (j,180,1.35,c)]
    slope = [(l*3+b,12,2.0), (b*15+h,45,1.8), (l*15+h,60,5.0), (j,180,3.6)]
    return fixed,slope,chem

def fit(X, y):
    l,a,b,h = X.T
    ab = a*3+b
    y = np.maximum(0.0,np.minimum(100.0,y))
    y = np.where(b==1,0.21*np.log((y+3.0)/(103.0-y)),
                 np.arcsin(np.sqrt((y+1.0)/102.0))-np.pi/4.0)
    act,sd = initial(X,y)
    g,d,chem = groups(X)
    cc = [np.zeros(n) for k,n,p,w in chem]
    dev = np.zeros(66)
    c0 = chem[0][3]
    wt = [np.bincount(k,w*w,minlength=n)+p for k,n,p,w in g]
    c = [np.zeros(n) for k,n,p,w in g]
    f = [np.zeros(n) for k,n,p in d]
    m = float(np.mean(y))
    r = y-m-act[ab]
    scale = np.ones(len(y))
    for t in range(52):
        for i,(k,n,p,w) in enumerate(g):
            r += c[i][k]*w
            c[i] = np.bincount(k,r*w,minlength=n)/wt[i]
            r -= c[i][k]*w
        cw = c0 + dev[ab]
        for i,(k,n,p,w) in enumerate(chem):
            r += cc[i][k]*cw
            cc[i] = np.bincount(k,r*cw,minlength=n)/(np.bincount(k,cw*cw,minlength=n)+p)
            r -= cc[i][k]*cw
        if t >= 12:
            s = sum(v[k] for v,(k,n,p,w) in zip(cc,chem))
            r += dev[ab]*s
            dev = np.bincount(ab,r*s,minlength=66)/(np.bincount(ab,s*s,minlength=66)+0.22)
            r -= dev[ab]*s
        r += act[ab]*scale
        act = np.bincount(ab,r*scale,minlength=66)/(np.bincount(ab,scale*scale,minlength=66)+0.28)
        r -= act[ab]*scale
        z = act[ab]/sd[b]
        for i,(k,n,p) in enumerate(d):
            r += f[i][k]*z
            f[i] = np.bincount(k,r*z,minlength=n)/(np.bincount(k,z*z,minlength=n)+p)
            r -= f[i][k]*z
        scale = 1.0+sum(v[k] for v,(k,n,p) in zip(f,d))/sd[b]
    return ((m,c,f,act,sd,cc,dev), (), 0)

def predict(state, X):
    (m,c,f,act,sd,cc,dev), aux, retained = state
    l,a,b,h = X.T
    g,d,chem = groups(X)
    scale = 1.0+sum(v[k] for v,(k,n,p) in zip(f,d))/sd[b]
    out = m + act[a*3+b]*scale
    for v,(k,n,p,w) in zip(c,g):
        out += v[k]*w
    for v,(k,n,p,w) in zip(cc,chem):
        out += v[k]*(w+dev[a*3+b])
    return np.where(b==1,-2.2+104.4/(1.0+np.exp(-out/0.21)),
                    -0.1+100.2*np.sin(np.maximum(0.0,np.minimum(1.57,out+np.pi/4.0)))**2)
