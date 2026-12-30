import numpy as np

def contrast(k):
    a = np.triu(np.ones((k,k)),1)-np.diag(np.arange(k))
    return a[:,1:]/np.sqrt(np.arange(1,k)*np.arange(2,k+1))

def cross(a,b):
    return (a[:,:,None]*b[:,None,:]).reshape(len(a),a.shape[1]*b.shape[1])

def features(X):
    m = contrast(5)
    a,b,c,d = [m[X[:,i]] for i in range(4)]
    p,r = (a+b)*0.7071,(a-b)*0.7071
    q,s = (c+d)*0.7071,(c-d)*0.7071
    l = np.array([[0.9,0.0],[-0.45,0.25],[-0.45,-0.25]])[X[:,4]]
    n = np.array([[0.8,0.5,0],[-0.8,0.5,0],[0,-0.5,0.25],[0,-0.5,-0.25]])[X[:,5]]
    h = [np.ones((len(X),1))*15,3.8*p,2.5*q,1.4*r,s,8*l,10*n,4*cross(l,n)]
    pairs = np.concatenate([1.25*cross(a,b),0.9*cross(c,d),1.6*cross(p,q),0.8*cross(p,s),0.8*cross(r,q),0.8*cross(r,s)],axis=1)
    h.extend([pairs,0.36*pairs*(X[:,5:6]==1)])
    ln = l[:,:1]*n[:,:2]
    for x,t in [(p,1.7),(q,1.25),(r,0.7),(s,0.6)]:
        h.extend([t*0.85*cross(x,l),t*cross(x,n),t*0.56*cross(x,ln)])
    return np.concatenate(h,axis=1)

def fit(X,y):
    a = features(X)
    w = np.ones(len(y))
    for i in range(10):
        t = a.T*w
        b = np.linalg.solve(t@a+0.23*np.eye(a.shape[1]),t@y)
        w = (1+((a@b-y)/1.85)**2)**(-0.85)
    cap = np.array([8.,15.,11.,11.])[X[:,5]]
    residual = cap*np.tanh((y-a@b)/cap)
    return (b,X,residual),len(b)+len(y),len(X)

def neighborhood(X,Y):
    l = np.array([[1,.41,.37],[.41,1,.94],[.37,.94,1.]])
    n = np.array([[1,.17,.14,.14],[.041,1,.052,.052],[.037,.044,1,.97],[.037,.044,.97,1]])
    ion = X[:,5,None]
    slope = np.array([1.48,.83,1.13,1.13])[ion]
    k = l[X[:,4,None],Y[None,:,4]]**slope*n[ion,Y[None,:,5]]
    width = np.array([.015,.004,.005,.005])[ion]
    for j in range(4):
        k *= np.where(X[:,j,None]==Y[None,:,j],1.,width)
    return k

def predict(state,X):
    b,refs,res = state
    y = features(X)@b
    damp = np.array([.20,.12,.145,.145])[X[:,5]]
    for i in range(0,len(X),256):
        k = neighborhood(X[i:i+256],refs)
        y[i:i+256] += (k@res)/(damp[i:i+256]+k.sum(axis=1))
    return y
