import numpy as np
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.linalg import lsqr

Z = (3,4,5,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,55,56,57,72,73,74,75,76,77,78,79,80,81,82,83)

GROUP = (1,2,13,1,2,13,14,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)
def geometry(X):
    pos = X[:,6:].reshape(-1,5,3)
    axial = np.argmin(np.sum((pos[:,2:,1:]-.5)**2,axis=2),axis=1)
    sel = axial[:,None]==np.arange(3)
    x = pos[:,:,0]
    u = np.abs((x[:,2:]-x[:,0:1]+.5)%1-.5)
    v = np.abs((x[:,2:]-x[:,1:2]+.5)%1-.5)
    ax = np.sum(np.where(sel,u,0),axis=1)
    bx = np.sum(np.where(sel,.5-v,0),axis=1)
    ae = np.sum(np.where(sel,0,.5-u),axis=1)*.5
    be = np.sum(np.where(sel,0,v),axis=1)*.5
    ab = np.abs((x[:,1]-x[:,0])%1-.5)
    return ax,bx,ae,be,ab

def design(X):
    a,b = np.searchsorted(Z,X[:,:2]).T
    g = ((X[:,2:5]==7).sum(axis=1)+4*(X[:,4]==9)+2*(X[:,2]==7)*(X[:,4]==9)+5*(X[:,4]==16)).astype(int)
    g = np.where(g==7,6,g)
    h,l = np.maximum(a,b),np.minimum(a,b)
    d = (X[:,5]-4.15)/0.35
    q = np.take((-.6,.1,.8,1.5,-1.3,-.6,-.6),g)
    fluor = 1.*(X[:,4]==9)-.29
    sulfur = 1.*(X[:,4]==16)-.14
    bend = q*q-.87
    ca,cb = np.take(GROUP,a)-1,np.take(GROUP,b)-1
    columns,values = [],[]
    size = 0
    def add(i,n,w):
        nonlocal size
        columns.append(i+size)
        values.append(np.broadcast_to(w,a.shape))
        size += n
    for i,n,w in ((a*52+b,2704,.098),(h*(h+1)//2+l,1378,.142)):
        add(i,n,w)
        add(i,n,.52*w*q)
    for f in (fluor*.063,bend*.034):
        add(a*52+b,2704,f)
        add(h*(h+1)//2+l,1378,1.42*f)
    add((ca*16+cb)*7+g,16*16*7,.043)
    for i,c in ((a,cb),(b,ca)):
        add(i*16+c,52*16,.136)
        add(i*16+c,52*16,.074*q)
        add(i*16+c,52*16,.045*bend)
        add(i*16+c,52*16,.074*fluor)
        add(i*16+c,52*16,.058*sulfur)
        add(i*7+g,364,.18)
        add(i,52,.23*q)
        add(i,52,.106*fluor)
        add(i,52,.117*bend)
        add(i,52,.65)
        add(i,52,.17*d)
        add(i,52,.035*d*d)
        add(i,52,.10*d*q)
        add(i*7+g,364,.061*d)
    disp = np.stack(geometry(X),1)
    amp = np.sqrt(np.mean(disp**2,axis=1))
    phase = amp**2/(amp**2+.075**2)
    ua,ub,va,vb,ab = disp.T
    length = X[:,5]
    shorta = np.sqrt(.25+(.5-va)**2)*length
    shortb = (.5-ub)*length
    for i,r,r0 in ((a,shorta,2.7),(b,shortb,1.95)):
        add(i*7+g,364,.078*phase)
        add(i,52,.095*phase*fluor)
        add(i,52,.11*phase*d)
        f = np.exp(np.clip(2.7*(r0-r),-4.,2.))
        add(i,52,.067*f)
        add(g,7,.085*f)
        add(i,52,.046*f*q)
        add(g,7,.11*f*phase)
    for i,c,u in ((a,cb,va),(b,ca,ub)):
        sat = u*u/(.093**2+u*u)
        add(i*7+g,364,.056*sat)
        add(i,52,.09*sat*fluor)
        add(i,52,.085*sat*d)
        add(i*16+c,52*16,.052*phase)
        add(i*16+c,52*16,.038*fluor*q)
        add(g,7,.115*sat*d)
        add(g,7,.092*sat*phase)
        add(i,52,.056*phase*d*q)
        add(i,52,.06*phase*bend)
        add(i,52,.055*phase*sulfur)
    add(g,7,.08*phase*d*d)
    for f in (phase,amp*amp*8):
        add(g,7,.23*f)
        add(a,52,.18*f)
        add(b,52,.18*f)
        add(g,7,.09*f*d)
    for u in disp.T:
        f = np.log1p((u*10)**2)*.85
        add(g,7,.20*f)
        add(a,52,.11*f)
        add(b,52,.11*f)
        add(g,7,.10*f*f)
        add(g,7,.10*f*d)
        add(a,52,.038*f*q)
        add(b,52,.038*f*q)
    add(g,7,.08*phase*d**3)
    add(g,7,1.5)
    add(g,7,.45*d)
    add(g,7,.12*d*d)
    add(g,7,.025*d**3)
    add(0*a,1,4.)
    m = len(columns)
    return csr_matrix((np.stack(values,1).ravel(),np.stack(columns,1).ravel(),np.arange(len(X)+1)*m),shape=(len(X),size))

def fit(X,y):
    F = design(X)
    reg = .096
    z = 1/np.sqrt(np.asarray(F.power(2).sum(axis=0)).ravel()+reg**2)
    root = np.ones(len(y))
    for _ in range(4):
        A = vstack((diags(root)@F@diags(z),diags(z*reg)),format='csr')
        w = z*lsqr(A,np.r_[root*y,np.zeros(len(z))],atol=1.e-8,btol=1.e-8,iter_lim=270)[0]
        root = (1.+((F@w-y)/.035)**2)**(-.25)
    return w,(),0

def predict(state,X):
    return design(X)@state[0]
