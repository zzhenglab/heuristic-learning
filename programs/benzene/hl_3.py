import numpy as np

def unit(v):
    d = np.sqrt(np.sum(v*v,axis=2))
    return v / d[:,:,None], d

def dot(a,b):
    return np.sum(a*b,axis=2)

def shift(x,k):
    return np.roll(x,k,axis=1)

def features(X):
    c = X[:,:6]
    e, r = unit(shift(c,-1)-c)
    b = -shift(e,1)
    h, s = unit(X[:,6:]-c)
    n, _ = unit(np.cross(e,b))
    u = (1-np.exp(-2.2*(r-1.40)))/0.044
    v = (1-np.exp(-1.9*(s-1.09)))/0.038
    a = (dot(e,b)+0.5)/0.03
    t = dot(h,e-b)/0.06
    z = dot(n,c.mean(axis=1,keepdims=True)-c)/0.06
    w = dot(n,h)/0.06
    fs = [u,v,a]
    left = shift(u,1)
    for f in (u,v,a,t,z,w):
        for k in range(4):
            fs.append(f*shift(f,k))
    for f in (v,a,t):
        p = -1 if f is t else 1
        for k in range(3):
            fs.append(f*(shift(u,-k)+p*shift(u,k+1)))
    for k in range(4):
        fs.extend([a*(shift(v,k)+shift(v,-k)),z*(shift(w,k)+shift(w,-k))])
    for k in (1,2):
        fs.extend([t*(shift(v,k)-shift(v,-k)),t*(shift(a,k)-shift(a,-k))])
    for f in (u,v,a):
        fs.extend([0.04*f*f*f,0.0009*f*f*f*f])
    for x,y,k,d in ((c,c,2,2.425),(c,c,3,2.80),(X[:,6:],X[:,6:],1,2.49),
                    (X[:,6:],X[:,6:],2,4.31),(X[:,6:],X[:,6:],3,4.98)):
        _, dist = unit(x-shift(y,k))
        g = (dist-d)/0.08
        fs.extend([g,g*g,0.02*g*g*g,0.001*g*g*g*g])
    for k,d in ((1,2.16),(2,3.41),(3,3.89)):
        g = (unit(X[:,6:]-shift(c,k))[1]-d)/0.06
        j = (unit(X[:,6:]-shift(c,-k))[1]-d)/0.06
        fs.extend([g+j,g*g+j*j,0.015*(g*g*g+j*j*j),0.001*(g**4+j**4)])
    ring = dot(e,np.cross(n,shift(n,-1)))/0.10
    hn, _ = unit(np.cross(h,e))
    hp, _ = unit(np.cross(-e,shift(h,-1)))
    side = dot(e,np.cross(hn,hp))/0.10
    for f in (ring,side):
        v2 = f*f
        fs.extend([v2,0.002*v2*v2,0.2*u*v2,0.1*(v+shift(v,-1))*v2,
                   0.1*(a+shift(a,-1))*v2,0.1*(t-shift(t,-1))*v2])
    plus = (dot(h,e)+0.5)/0.04
    minus = (dot(h,b)+0.5)/0.04
    for g,j in ((plus,minus),(plus+minus,plus+minus)):
        q = g*g + j*j
        fs.extend([q,0.02*(g**3+j**3),0.0009*(g**4+j**4),0.15*v*q,
                   0.15*(g*g*u+j*j*left),0.15*(g*u*u+j*left*left)])
    for g in (t,z,w):
        fs.extend([0.001*g**4,0.001*g*g*v*v,0.001*g*g*a*a])
    fs.extend([0.1*v*w*w,0.2*v*t*t,0.2*a*t*t,0.2*a*w*w,
               0.2*(u+left)*a*a,0.2*(u+left)*t*t,0.2*(u+left)*w*w])
    paxis, _ = unit(np.cross(e-h,b-h))
    plane, _ = unit(np.cross(e*r[:,:,None]-h*s[:,:,None],
                             b*shift(r,1)[:,:,None]-h*s[:,:,None]))
    for axis in (paxis,plane):
        up = dot(axis,h)/0.04
        spin = dot(e,np.cross(axis,shift(axis,-1)))/0.075
        twist = spin*spin
        fs.extend([up*up,spin*spin,0.01*up*up*up*up,0.002*twist*twist,
                   0.1*u*twist,0.05*(v+shift(v,-1))*twist,
                   0.05*(a+shift(a,-1))*twist,0.05*(t-shift(t,-1))*twist])
        for k in (1,2,3):
            fs.extend([up*shift(up,k),spin*shift(spin,k)])
        for f in (a,v,left+u):
            fs.extend([0.1*up*up*f,0.1*f*up*z])
    hyd = X[:,6:]
    channels = []
    for x,y,k,d in ((c,c,1,1.40),(c,c,2,2.425),(c,c,3,2.80),
                    (hyd,hyd,1,2.49),(hyd,hyd,2,4.31),(hyd,hyd,3,4.98),
                    (hyd,c,0,1.09),(hyd,c,1,2.16),(hyd,c,-1,2.16),
                    (hyd,c,2,3.41),(hyd,c,-2,3.41),(hyd,c,3,3.89)):
        d1 = unit(x-shift(y,k))[1]
        d2 = unit(x-shift(y,-k))[1]
        channels.append(np.concatenate(((d-d*d/d1).T,(d-d*d/d2).T))/0.055)
    out = [f.sum(axis=1) for f in fs]
    for i,g in enumerate(channels):
        for j in range(i,len(channels)):
            out.append(0.05*np.sum(g*channels[j],axis=0))
    fields = (u,v,a,t,z,w)
    rot = [[np.ascontiguousarray(shift(f,k).T) for k in range(6)] for f in fields]
    edge = (1,0,0,0,0,0)
    parity = (1,1,1,-1,1,1)
    for i in range(4):
        for j in range(i,6):
            for k in range(j,6):
                if j<4 and k>=4:
                    continue
                p = parity[i]*parity[j]*parity[k]
                for l in range(6):
                    for m in range(6):
                        a1 = (edge[j]-edge[i]-l)%6
                        b1 = (edge[k]-edge[i]-m)%6
                        code = 6*l+m
                        alt = 6*a1+b1
                        if alt<code or (alt==code and p<0):
                            continue
                        if j==k and l>m:
                            continue
                        if i==j and l>3:
                            continue
                        x = 2*l+edge[i]-edge[j]
                        z1 = 2*m+edge[i]-edge[k]
                        d = max(min(x%12,(-x)%12),min(z1%12,(-z1)%12),
                                min((x-z1)%12,(z1-x)%12))
                        if d>4:
                            continue
                        f = rot[j][l]*rot[k][m]+p*rot[j][a1]*rot[k][b1]
                        weight = 0.011/(1+0.16*d*d)
                        out.append(weight*np.sum(rot[i][0]*f,axis=0))
    return np.stack(out,axis=1)

def fit(X,y):
    F = features(X)
    mu = F.mean(axis=0)
    m = y.mean()
    F = F-mu
    beta = np.linalg.solve(F.T@F+0.035*np.eye(F.shape[1]), F.T@(y-m))
    return (beta,m-mu@beta),beta.size+1,0

def predict(state,X):
    beta,intercept = state
    return intercept+features(X)@beta
