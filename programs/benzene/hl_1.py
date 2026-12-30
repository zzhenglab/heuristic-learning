import numpy as np

def features(X):
    a = np.arange(6) * (np.pi/3)
    r = np.array([1.397]*6 + [2.486]*6)
    q = r[:,None] * np.tile(np.stack((np.cos(a),np.sin(a)),axis=1),(2,1))
    ref = np.sqrt(np.sum((q[:,None]-q[None,:])**2,axis=-1))
    delta = X[:,:,None,:]-X[:,None,:,:]
    d = (np.sqrt(np.sum(delta*delta,axis=-1))-ref)/0.04
    s = np.arange(6)
    ring = np.concatenate(((s[:,None]+s)%6,(s[:,None]-s)%6))
    order = np.concatenate((ring,ring+6),axis=1)
    i,j = np.triu_indices(12,1)
    d = d.reshape(len(X),144)
    v = np.take(d,12*order[:,i]+order[:,j],axis=1)
    u = np.take(d,12*order[:,[0,0,0,0,0,0,0,6,6,6]]+order[:,[6,1,2,3,7,8,9,7,8,9]],axis=1)
    weight = np.minimum(1.0,(1.8/np.maximum(ref,1.0))**2)
    anchors = weight[[0,0,0,0,0,0,0,6,6,6],[6,1,2,3,7,8,9,7,8,9]]
    product = (u*anchors).transpose(0,2,1)@(v*weight[i,j])/12
    local = np.take(d,12*order[:,[0,0,1,0,1,1,0,6,0,6]]+order[:,[1,6,7,5,2,5,2,1,7,7]],axis=1)
    i,j = np.triu_indices(10)
    pairs = local[:,:,i]*local[:,:,j]
    cubic = local.transpose(0,2,1)@pairs/12
    keep = np.arange(10)[:,None] <= i
    b = u[:,:,:2]
    return np.column_stack((u.mean(1),product.reshape(len(X),-1),0.08*cubic[:,keep],
                            (b**3).mean(1),(b**4).mean(1),0.03*(b**5).mean(1)))

def fit(X,y):
    z = features(X)
    m = z.mean(0)
    z = z-m
    intercept = y.mean()
    gram = z.T@z
    w = np.linalg.solve(gram+1e-4*np.eye(len(gram)),z.T@(y-intercept))
    return (intercept-m@w,w),w.size+1,0

def predict(state,X):
    b,w = state
    return b+features(X)@w
