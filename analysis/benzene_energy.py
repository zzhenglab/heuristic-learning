import numpy as np

W = [-146536.15745548074, 1.8863893856940777, -0.8122000291885405,
     118.13596972738237, -41.8135226536397, -154.6889577591311,
     36.979984641314445, 31.322366962356064, -9.596659515571,
     -1.3365313005092867, 41.49923118059397, -11.709765100997299,
     98.44954851712531, -88.0196633109282, -18.067059158050554,
     -33.798960451647474, 5.535729928968161, 494.1436883635299,
     108.18870226799646, -67.47058581710024, 390.5631048525587]

def dot(u,v):
    return (u*v).sum(-1)

def shift(x,i=1):
    return np.roll(x,-i,axis=1)

def unit(v):
    r=np.sqrt(dot(v,v))
    return v/r[...,None],r

def ring(z,R):
    c,h=R[:,z==6],R[:,z==1]
    if c.shape[1:]!=(6,3) or h.shape[1:]!=(6,3) or not np.isfinite(R).all():
        raise ValueError("Expected a batch of finite benzene coordinates")
    d=c.real[:,:,None]-c.real[:,None]
    b=c.real[:,:,None]-h.real[:,None]
    a=(dot(d,d)<1.90**2)&~np.eye(6,dtype=bool)
    link=dot(b,b)<1.58**2
    if not ((a.sum(2)==2).all() and (link.sum(2)==1).all() and (link.sum(1)==1).all()):
        raise ValueError("Outside intact C6H6 topology")
    m=np.arange(len(R))
    j=np.zeros((len(R),6),int)
    j[:,1]=a[:,0].argmax(1)
    for k in range(2,6):
        nb=a[m,j[:,k-1]]
        nb[m,j[:,k-2]]=False
        j[:,k]=nb.argmax(1)
    if not (np.sort(j)==np.arange(6)).all():
        raise ValueError("Expected one cycle")
    m=m[:,None]
    return c[m,j],h[m,link.argmax(2)[m,j]]

def relative(z,R):
    c,H=ring(np.asarray(z),np.asarray(R))
    q,r=unit(shift(c)-c)
    u,s=unit(H-c)
    p=-shift(q,-1)
    n,_=unit(np.cross(q,p))
    x=-np.expm1(-2*(r-1.40))/2
    y=-np.expm1(-2*(s-1.09))/2
    a=dot(p,q)+.5
    h=dot(q-p,u)/2
    f=np.arcsin(dot(n,u))
    t=dot(np.cross(n,shift(n)),q)
    return (x*(W[1]+W[17]*x+W[18]*shift(x)+W[19]*shift(x,2))+
            y*(W[2]+W[20]*y)+
            a*(W[3]*a+W[4]*(shift(h)-shift(h,-1))/2+W[5]*(x+shift(x,-1))/2+W[6]*y)+
            f*(W[7]*f+W[8]*shift(f)+W[9]*shift(f,3)+W[10]*(t-shift(t,-1))/2+
               W[11]*(shift(t)-shift(t,-2))/2)+
            h*(W[12]*h+W[13]*(x-shift(x,-1))/2+W[14]*(shift(x)-shift(x,-2))/2)+
            t*(W[15]*shift(t)+W[16]*shift(t,3))).sum(1)

def energy(z,R):
    return W[0]+relative(z,R)

def forces(z,R):

    R=np.asarray(R,dtype=float)
    F=np.empty_like(R)
    delta=np.eye(36).reshape(1,36,12,3)*1e-20j
    for j in range(0,len(R),64):
        X=R[j:j+64,None]+delta
        F[j:j+64]=-relative(z,X.reshape(-1,12,3)).imag.reshape(-1,12,3)/1e-20
    return F

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Batch z[12] and R[n,12,3] in angstrom.")
    p.add_argument("input")
    p.add_argument("output")
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as d:
        z,R=d["z"],d["R"]
    np.savez(a.output,E=energy(z,R),F=forces(z,R))
