import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import LinearOperator, cg

ELEMENTS = (3,4,5,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,55,56,57,72,73,74,75,76,77,78,79,80,81,82,83)
ANIONS = ((7,7,7),(7,7,8),(7,8,8),(7,8,9),(8,8,8),(8,8,9),(8,8,16))
GROUP = (1,2,13,1,2,13,14,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)
RADIUS = (128,96,84,166,141,121,111,203,176,170,160,153,139,139,132,126,124,132,122,122,120,119,220,195,190,175,164,154,146,142,139,145,144,142,139,139,138,244,215,207,175,170,162,151,144,141,136,136,132,145,146,148)
EN = (.98,1.57,2.04,.93,1.31,1.61,1.90,.82,1,1.36,1.54,1.63,1.66,1.55,1.83,1.88,1.91,1.9,1.65,1.81,2.01,2.18,.82,.95,1.22,1.33,1.6,2.16,2.2,2.28,2.2,1.93,1.69,1.78,1.96,2.05,2.1,.79,.89,1.10,1.3,1.5,2.36,1.9,2.2,2.2,2.28,2.54,2,1.62,2.33,2.02)
VALENCE = (1,2,3,1,2,3,4,1,2,3,4,5,6,4,3,3,2,2,2,3,4,5,1,2,3,4,5,6,4,3,2,1,2,3,4,5,6,1,2,3,4,5,6,6,4,4,4,3,2,3,4,3)

def index(X):
    a,b = np.searchsorted(ELEMENTS, X[:,:2]).T
    g = np.argmax(np.all(X[:,None,2:5] == ANIONS, axis=2), axis=1)
    return (52*a+b)*7+g

def rbf(Z):
    return np.exp(-.5*cdist(Z,Z,'sqeuclidean'))

def kernels():
    col = np.array(GROUP)
    val = np.array(VALENCE)
    shell = np.searchsorted([10,18,36,54], ELEMENTS)
    chem = np.column_stack((np.array(RADIUS)/42,np.array(EN)/.62,val/2.0,col/5.0))
    periodic = np.column_stack((col/1.65,shell/2.5))
    K = .42*rbf(chem) + .29*rbf(periodic) + .13*(col[:,None]==col) + .16*np.eye(52)
    charge = np.array([9,8,7,6,6,5,6])
    types = np.array([[3,0,0],[2,0,0],[1,0,0],[1,1,0],[0,0,0],[0,1,0],[0,0,1]])
    L = .62*rbf(charge[:,None]/1.45) + .28*rbf(types/1.5) + .1*np.eye(7)
    return .58+.42*K, .56+.44*K, .62+.38*L

def transform(A,B,C,x):
    z = A @ x.reshape(52,-1)
    z = B @ z.reshape(52,52,7)
    return (z @ C.T).ravel()

def geometry(X):
    r = X[:,6:].reshape(-1,5,3)
    pos = r[:,2:,:]
    k = np.argmin(np.sum((pos[:,:,1:]-.5)**2,axis=2),axis=1)
    ap = np.arange(3)[None,:] == k[:,None]
    def shift(t):
        return (t+.5)%1.-.5
    d = shift(r[:,1,0]-r[:,0,0]-.5)
    p = np.sum(ap*shift(pos[:,:,0]-r[:,0,None,0]),axis=1)
    e = shift(pos[:,:,0]-r[:,1,None,0])
    e2 = .5*np.sum((~ap)*np.sin(np.pi*e)**2,axis=1)
    e1 = .5*np.sum((~ap)*np.tanh(9*abs(e)),axis=1)
    l = (X[:,5]-4.12)/.35
    axial = shift(p-d)
    ae = shift(e+d[:,None]+.5)
    split = .5*np.sum((~ap)*np.tanh(8*abs(ae)),axis=1)
    strain = .5*np.sum((~ap)*np.sin(2*np.pi*e)**2,axis=1)
    axial2 = np.sin(np.pi*axial)**2
    charge = np.sum(np.where(X[:,2:5]==7,1.,np.where(X[:,2:5]==9,-1.,0.)),axis=1)
    return np.column_stack((l*.42,l*l*.095,np.sin(np.pi*p)**2*1.5,e2*1.6,
                np.tanh(10*abs(p))*.28,e1*.32,np.tanh(10*abs(d))*.28,.27*e2*l,
                np.tanh(10*abs(axial))*.3,axial2*1.55,strain*.36,split*.4,
                .055*(charge-1.)*l,.11*e2*(charge-1.)))

def design(X):
    ids = index(X)
    a,b,g = ids//364,(ids//7)%52,ids%7
    G = geometry(X)
    n,m = G.shape
    def effect(idx,width,scale):
        cols = (idx[:,None]*m+np.arange(m)).ravel()
        return csr_matrix((scale*G.ravel(),cols,np.arange(n+1)*m),shape=(n,width*m))
    parts = [effect(a,52,.25),effect(b,52,.25),effect(g,7,.32)]
    val = np.asarray(VALENCE)
    col = np.asarray(GROUP)-1
    q = np.asarray([9,8,7,6,6,5,6])[g]
    def terms(idx,width,M):
        p = M.shape[1]
        j = (idx[:,None]*p+np.arange(p)).ravel()
        return csr_matrix((M.ravel(),j,np.arange(n+1)*p),shape=(n,width*p))
    gap = q-val[a]-val[b]
    balance = np.column_stack((.055*np.tanh(.9*gap),.048*np.exp(-.5*gap**2)))
    for i,j in ((a,b),(b,a)):
        need = (q-val[j])[:,None]
        levels = np.arange(-1,9)[None,:]
        response = .06*np.exp(-.7*(need-levels)**2)
        parts.extend((terms(col[i],16,response),terms(i,52,balance)))
    return hstack(parts,format='csr')

def infer(X,y,K,steps,weight=1.):
    ids = index(X)
    D = design(X).multiply(np.asarray(weight).reshape(-1,1)).tocsr()
    A,B,C = K
    a,U = np.linalg.eigh(A)
    b,V = np.linalg.eigh(B)
    c,W = np.linalg.eigh(C)
    eig = (a[:,None,None]*b[None,:,None]*c).ravel()
    lam = .0016
    H = np.sqrt(eig/(eig+lam))
    n = len(H)
    G = (D.T@D).toarray()
    G[np.diag_indices(len(G))] += lam
    L = cholesky(G,lower=True)
    def inv(x,trans=0):
        return solve_triangular(L,x,lower=True,trans=trans,check_finite=False)
    def adj(x):
        v = np.bincount(ids,weights=x*weight,minlength=n)
        return H*transform(U.T,V.T,W.T,v)
    def basic(v):
        return transform(U,V,W,H*v)
    def action(x):
        v,w = x[:n],x[n:]
        t = basic(v)[ids]*weight
        return np.concatenate((v*(1-H*H)+adj(t+D@inv(w,1)),w+inv(D.T@t)))
    target = (y-1.45)*weight
    rhs = np.concatenate((adj(target),inv(D.T@target)))
    S = LinearOperator((len(rhs),len(rhs)),matvec=action,dtype=float)
    sol = cg(S,rhs,tol=1e-10,maxiter=steps,atol=0)[0]
    beta = inv(sol[n:],1)
    return U,V,W,H*sol[:n],beta

def covariance(Z):
    M = Z.reshape(len(Z),-1)
    C = M@M.T
    scale = np.sqrt(np.diag(C)+.15*np.mean(np.diag(C)))
    return C/np.outer(scale,scale)

def adapt(K,latent):
    A,B,C = K
    U,V,W,x,beta = latent
    z = transform(U,V,W,x).reshape(52,52,7)
    z = z - z.mean(axis=0,keepdims=True)
    z = z - z.mean(axis=1,keepdims=True)
    t = z-z.mean(axis=2,keepdims=True)
    L = .6*covariance(z)+.4*covariance(t)
    R = .6*covariance(z.transpose(1,0,2))+.4*covariance(t.transpose(1,0,2))
    T = covariance(z.transpose(2,0,1))
    return .50*A+.25+.25*L, .50*B+.24+.26*R, .50*C+.24+.26*T

def fit(X,y):
    K = kernels()
    model = infer(X,y,K,185)
    for steps in (235,330):
        resid = y-predict((model,(),0),X)
        weight = (1.+(resid/.014)**2)**(-.25)
        model = infer(X,y,adapt(K,model),steps,weight)
    return (model,(),0)

def predict(state,X):
    U,V,W,coeff,beta = state[0]
    return 1.45+transform(U,V,W,coeff)[index(X)]+design(X)@beta
