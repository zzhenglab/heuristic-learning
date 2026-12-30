import numpy as np

def carbon(X,Z,i,r):
    h = np.eye(5) - 0.2
    e = np.array([0.0,-1.0,-0.85,0.45,0.90])
    g = np.diag([0.55,1.15,0.72,0.68,1.5]) + 0.42*np.outer(e,e)
    g = (h @ g @ h)*0.86
    u = g[X[:,i,None],Z[None,:,i]]
    v = g[X[:,i+1,None],Z[None,:,i+1]]
    x = g[X[:,i,None],Z[None,:,i+1]]
    t = g[X[:,i+1,None],Z[None,:,i]]
    return 0.9*(u+v+r*(x+t)),0.9*(u*v+r*x*t)

def ion(X,Z,i,r):
    size = i-1
    g = np.eye(size)
    g[-2,-1] = r
    g[-1,-2] = r
    if i == 5:
        g[0,1] = 0.16
        g[1,0] = 0.16
    h = np.eye(size) - 1.0/size
    g = h @ g @ h
    return g[X[:,i,None],Z[None,:,i]]

def kernel(X,Z):
    a,b = carbon(X,Z,0,0.50)
    c,d = carbon(X,Z,2,0.26)
    l = ion(X,Z,4,0.96)
    n = ion(X,Z,5,0.96)
    k = 100.0 + 9.0*(a+c)
    k += 49.0*(ion(X,Z,4,0.8)+ion(X,Z,5,0.8))
    k += b + d + a*c + 4.0*l*n + (a+c)*(0.8*l+3.1*n)
    k += 0.45*(b*c + a*d) + 0.25*b*d
    k += (b+d+a*c)*(0.18*l+2.05*n) + 0.45*(a+c)*l*n
    k += (b*c+a*d)*(0.05*l+0.64*n)
    return k

def fit(X,y):
    k = kernel(X,X)
    noise = np.array([0.08,0.55,0.19,0.18,0.78])
    base = 0.18 + 0.28*(1.0+np.sum(noise[X[:,:4]],axis=1))**2
    reg = base
    for step in range(8):
        coef = np.linalg.solve(k + np.diag(reg),y)
        reg = base*np.sqrt(1.0+(reg*coef)**2)
    return (X.copy(),coef), len(coef), len(y)

def predict(state,X):
    z,coef = state
    return kernel(X,z) @ coef
