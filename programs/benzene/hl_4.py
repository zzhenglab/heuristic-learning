import numpy as np

def norm(v):
    return np.sqrt(np.sum(v*v,axis=-1))

def dot(v,w):
    return np.sum(v*w,axis=-1)

def unit(v):
    return v/norm(v)[...,None]

def features(X):
    c = X[:,:6]
    h = X[:,6:]-c
    r = np.roll(c,-1,axis=1)-c
    u = unit(r)
    v = -np.roll(u,1,axis=1)
    w = unit(h)
    normal = unit(np.cross(v-w,u-w))
    height = dot(normal,w)
    plane = 1-height*height
    sine = dot(np.cross(normal,np.roll(normal,-1,axis=1)),u)
    z = np.arcsin(sine/np.sqrt(plane*np.roll(plane,-1,axis=1)))/0.075
    a = (1-np.exp(-2.0*(norm(r)-1.4)))/0.04
    b = (1-np.exp(-2.0*(norm(h)-1.09)))/0.04
    angle = np.arccos((dot(u,v)-height*height)/plane)
    t = (angle-2*np.pi/3)/0.04
    d = np.arcsin(dot(u-v,w)/(2*plane*np.sin(0.5*angle)))/0.05
    p = np.arcsin(height)/0.035
    g = np.stack((a,b,t,d,z,p),axis=-1)
    f = np.stack((np.roll(a,1,axis=1),b,t,-d,np.roll(z,1,axis=1),-p),axis=-1)[:,::-1,:]
    g = np.concatenate((g,f),axis=0)
    out = [g[:,:,:3].mean(axis=1)]
    for k in range(4):
        q = np.roll(g,-k,axis=1)
        for i,j in [(0,4),(4,6)]:
            m = g[:,:,i:j].transpose(0,2,1) @ q[:,:,i:j]
            if k==0 or k==3:
                x,y = np.triu_indices(j-i)
                out.append(m[:,x,y]/6)
            else:
                out.append(m.reshape(len(g),-1)/6)
    out = np.concatenate(out,axis=1)
    n = len(X)
    sym = (out[:n]+out[n:])*10
    m = g*g
    mm = m.transpose(0,2,1)
    tri = np.triu_indices(6)
    q = (mm@m)[:,tri[0],tri[1]]
    q = np.concatenate((q,(mm@np.roll(m,-1,axis=1)).reshape(len(g),-1)),axis=1)
    quartic = (q[:n]+q[n:])/60
    first = np.concatenate((g,np.roll(g,1,axis=1)[:,:,[0,4]]),axis=2)
    j,k = np.triu_indices(8)
    sel = ((j==4)|(j==5)|(j==7)) == ((k==4)|(k==5)|(k==7))
    pair = first[:,:,j[sel]]*first[:,:,k[sel]]
    local = (g[:,:,:4].transpose(0,2,1)@pair).reshape(len(g),-1)
    local = (local[:n]+local[n:])/12
    edge = np.concatenate((g,np.roll(g,-1,axis=1)[:,:,[1,2,3,5]]),axis=2)
    j,k = np.triu_indices(10)
    sel = (((j==4)|(j==5)|(j==9)) == ((k==4)|(k==5)|(k==9))) & (k>=6)
    pair = edge[:,:,j[sel]]*edge[:,:,k[sel]]
    adj = (g[:,:,:4].transpose(0,2,1)@pair).reshape(len(g),-1)
    adj = (adj[:n]+adj[n:])/18
    baseline = np.stack((a,b,t,d,z,p),axis=2)
    single = (baseline**4).mean(axis=1)
    axis = unit(np.cross(v,u))
    axis2 = np.roll(axis,-1,axis=1)
    axial = dot(np.cross(axis,axis2),u)/0.10
    improper = dot(axis,w)/0.10
    neighbor = np.roll(improper,-1,axis=1)
    tilt = improper-neighbor
    bend = improper+neighbor
    curv = np.stack((axial*axial,tilt*tilt,axial*tilt,bend*bend),axis=2)
    stretch = np.stack((a,a*a*0.15,0.5*(np.roll(a,1,axis=1)+np.roll(a,-1,axis=1)),
                     (b+np.roll(b,-1,axis=1))*0.5,(t+np.roll(t,-1,axis=1))*0.5),axis=2)
    coupling = (stretch.transpose(0,2,1)@curv).reshape(n,-1)/12
    pure = np.stack((axial**4,improper**4,tilt**4,bend**4,axial**2*tilt**2,axial**2*bend**2),axis=2)
    torsion = np.concatenate((curv.mean(axis=1)*4,coupling,pure.mean(axis=1)*0.04),axis=1)
    return np.concatenate((sym,local,adj,0.026*cubic(g[:n]),quartic*0.55,0.30*single,torsion),axis=1)

def cubic(g):

    phase = np.exp(-1j*np.pi*np.arange(6)/6)
    matrix = np.ones((6,6),dtype=np.complex128)
    matrix[0] = phase
    matrix[4] = phase
    matrix[3] = 1j
    matrix[5] = 1j
    theta = np.arange(6)
    freq = g.transpose(0,2,1) @ np.exp((-1j*np.pi/3)*np.outer(theta,theta))
    modes = (freq*matrix/np.sqrt(6)).reshape(len(g),36).T.copy()
    a,b = np.triu_indices(36)
    i = np.repeat(a,6)
    j = np.repeat(b,6)
    k = (-(i+j))%6 + np.tile(np.arange(6)*6,len(a))
    valid = (j<=k) & (((i//24+j//24+k//24)%2)==0)
    i,j,k = i[valid],j[valid],k[valid]
    r = np.stack((i,j,k))
    c = np.sort((r//6)*6+(-r)%6,axis=0)
    rank = np.array([1296,36,1])
    select = (rank@r)<=(rank@c)
    i,j,k = i[select],j[select],k[select]
    return (modes[i]*modes[j]*modes[k]).real.T

def fit(X,y):
    a = features(X)
    weight = np.exp(-0.18*(y-y.mean()))
    mu = (weight@a)/weight.sum()
    mean = (weight@y)/weight.sum()
    a = a-mu
    ta = a.T*weight
    w = np.linalg.solve(ta@a+0.45*np.eye(len(mu)),ta@(y-mean))
    return (mean-mu@w,w),len(w)+1,0

def predict(state,X):
    b,w = state
    return b+features(X)@w
